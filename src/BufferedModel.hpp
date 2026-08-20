/*
 * Buffered model processing
 *
 * Runs neural model inference on a dedicated realtime worker thread instead of
 * on the audio thread. The audio thread hands over a block and immediately
 * receives the *previous* block's output, so the expensive work lands on a
 * different core and the audio thread's DSP load drops sharply. The cost is
 * exactly one block of latency, which the plugin reports via its latency port.
 *
 * Derived from BufferedDSP by Filipe Coelho <falktx@falktx.com> (ISC), which
 * MOD carried as 01_mono-buffered-optimizations.patch against NAM Core.
 * Adapted here for NeuralAudio, with two behavioural fixes:
 *
 *   - the worker processes exactly the block length the host gave us, rather
 *     than always processing the full allocated buffer size
 *   - swapping models no longer sleeps on the audio thread; the new pointer is
 *     published atomically and the non-realtime worker waits for the old one to
 *     fall out of use before freeing it
 *
 * SPDX-License-Identifier: ISC
 */

#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <cstdlib>

#include <NeuralAudio/NeuralModel.h>

#if defined(_WIN32)
# define NAM_BUFFERED_SUPPORTED 0
#else
# define NAM_BUFFERED_SUPPORTED 1
# include <pthread.h>
# include <unistd.h>
# ifdef __APPLE__
#  include <mach/mach.h>
#  include <mach/semaphore.h>
# else
#  include <semaphore.h>
# endif
#endif

#if defined(__SSE2_MATH__)
# include <xmmintrin.h>
#endif

namespace NAM {

#if NAM_BUFFERED_SUPPORTED

class BufferedModel
{
	std::atomic<NeuralAudio::NeuralModel*> requestedModel{ nullptr };
	std::atomic<NeuralAudio::NeuralModel*> inUseModel{ nullptr };

	float* bufferedInput = nullptr;
	float* bufferedOutput = nullptr;
	uint32_t bufferSize = 0;
	std::atomic<uint32_t> frames{ 0 };

#ifdef __APPLE__
	mach_port_t semBgTask = {};
	semaphore_t semBgProcStart = {};
	semaphore_t semBgProcFinished = {};
#else
	sem_t semBgProcStart = {};
	sem_t semBgProcFinished = {};
#endif

	pthread_mutex_t mutexI, mutexO;
	pthread_t thread = {};
	// written by the audio/host thread, read by the worker -- must be atomic,
	// the original used a plain `volatile bool`
	std::atomic<bool> running{ false };

	void semStartPost()
	{
#ifdef __APPLE__
		semaphore_signal(semBgProcStart);
#else
		sem_post(&semBgProcStart);
#endif
	}

	void semStartWait()
	{
#ifdef __APPLE__
		semaphore_wait(semBgProcStart);
#else
		sem_wait(&semBgProcStart);
#endif
	}

	void semFinishedPost()
	{
#ifdef __APPLE__
		semaphore_signal(semBgProcFinished);
#else
		sem_post(&semBgProcFinished);
#endif
	}

	void semFinishedWait()
	{
#ifdef __APPLE__
		semaphore_wait(semBgProcFinished);
#else
		sem_wait(&semBgProcFinished);
#endif
	}

public:
	BufferedModel()
	{
#ifdef __APPLE__
		semBgTask = mach_task_self();
		semaphore_create(semBgTask, &semBgProcStart, SYNC_POLICY_FIFO, 0);
		semaphore_create(semBgTask, &semBgProcFinished, SYNC_POLICY_FIFO, 0);
#else
		sem_init(&semBgProcStart, 0, 0);
		sem_init(&semBgProcFinished, 0, 0);
#endif

		pthread_mutexattr_t attr;
		pthread_mutexattr_init(&attr);
		pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
		pthread_mutex_init(&mutexI, &attr);
		pthread_mutex_init(&mutexO, &attr);
		pthread_mutexattr_destroy(&attr);
	}

	~BufferedModel()
	{
		stop();

		pthread_mutex_destroy(&mutexI);
		pthread_mutex_destroy(&mutexO);

#ifdef __APPLE__
		semaphore_destroy(semBgTask, semBgProcStart);
		semaphore_destroy(semBgTask, semBgProcFinished);
#else
		sem_destroy(&semBgProcStart);
		sem_destroy(&semBgProcFinished);
#endif

		delete[] bufferedInput;
		delete[] bufferedOutput;
	}

	BufferedModel(const BufferedModel&) = delete;
	BufferedModel& operator=(const BufferedModel&) = delete;

	bool isRunning() const noexcept { return running.load(std::memory_order_acquire); }

	// not realtime safe -- allocates
	void setBufferSize(const uint32_t newBufferSize)
	{
		if (bufferSize == newBufferSize || newBufferSize == 0)
			return;

		const bool wasRunning = running.load(std::memory_order_acquire);

		if (wasRunning)
			stop();

		bufferSize = newBufferSize;

		delete[] bufferedInput;
		delete[] bufferedOutput;

		bufferedInput = new float[newBufferSize];
		bufferedOutput = new float[newBufferSize];
		std::memset(bufferedInput, 0, sizeof(float) * newBufferSize);
		std::memset(bufferedOutput, 0, sizeof(float) * newBufferSize);

		if (wasRunning)
			start();
	}

	void start()
	{
		if (running.load(std::memory_order_acquire) || bufferSize == 0)
			return;

		running.store(true, std::memory_order_release);

		struct sched_param sched_param = {};
		sched_param.sched_priority = 40;

#ifdef __MOD_DEVICES__
		int rtprio;
		const char* const srtprio = std::getenv("MOD_PLUGIN_THREAD_PRIORITY");
		if (srtprio != nullptr && (rtprio = std::atoi(srtprio)) > 0)
			sched_param.sched_priority = rtprio - 1;
#endif

		pthread_attr_t attr;
		pthread_attr_init(&attr);
		pthread_attr_setscope(&attr, PTHREAD_SCOPE_SYSTEM);
		pthread_attr_setinheritsched(&attr, PTHREAD_EXPLICIT_SCHED);
		pthread_attr_setschedpolicy(&attr, SCHED_FIFO);
		pthread_attr_setschedparam(&attr, &sched_param);

		// fall back to a normal-priority thread where realtime is not permitted
		if (pthread_create(&thread, &attr, _run, this) != 0)
		{
			pthread_attr_destroy(&attr);
			pthread_attr_init(&attr);

			if (pthread_create(&thread, &attr, _run, this) != 0)
			{
				running.store(false, std::memory_order_release);
				pthread_attr_destroy(&attr);
				return;
			}
		}

		pthread_attr_destroy(&attr);
	}

	void stop()
	{
		if (!running.load(std::memory_order_acquire))
			return;

		running.store(false, std::memory_order_release);
		semStartPost();
		pthread_join(thread, nullptr);
		thread = {};
		inUseModel.store(nullptr);

		// drain, so a later start() begins from a known state
#ifndef __APPLE__
		while (sem_trywait(&semBgProcFinished) == 0) {}
#endif
	}

	// realtime safe -- just publishes the pointer
	void setModel(NeuralAudio::NeuralModel* const model) noexcept
	{
		requestedModel.store(model, std::memory_order_release);
	}

	// NOT realtime safe -- call from the LV2 worker thread before freeing a
	// model, so the background thread cannot still be inside its Process()
	void waitForModelRelease(NeuralAudio::NeuralModel* const model) const noexcept
	{
		if (model == nullptr)
			return;

		while (inUseModel.load(std::memory_order_acquire) == model)
			usleep(500);
	}

	// clear the one-block history, e.g. when the toggle is switched on
	void reset() noexcept
	{
		pthread_mutex_lock(&mutexO);
		if (bufferedOutput != nullptr)
			std::memset(bufferedOutput, 0, sizeof(float) * bufferSize);
		pthread_mutex_unlock(&mutexO);
	}

	// realtime safe. Processes in place: `buf` carries the input in and comes
	// back holding the previous block's output. Returns false if the worker is
	// not usable, in which case the caller should process inline instead.
	bool process(float* const buf, const uint32_t len) noexcept
	{
		if (!running.load(std::memory_order_acquire) || len == 0 || len > bufferSize)
			return false;

		frames.store(len, std::memory_order_relaxed);

		semFinishedWait();

		pthread_mutex_lock(&mutexI);
		std::memcpy(bufferedInput, buf, sizeof(float) * len);
		pthread_mutex_unlock(&mutexI);

		pthread_mutex_lock(&mutexO);
		std::memcpy(buf, bufferedOutput, sizeof(float) * len);
		pthread_mutex_unlock(&mutexO);

		semStartPost();

		return true;
	}

private:
	static void* _run(void* const arg)
	{
		static_cast<BufferedModel*>(arg)->run();
		return nullptr;
	}

	void run()
	{
		if (bufferSize == 0)
			return;

		float* tmp = new float[bufferSize];
		std::memset(tmp, 0, sizeof(float) * bufferSize);

		// disable denormals and enable flush to zero
		{
#if defined(__SSE2_MATH__)
			_mm_setcsr(_mm_getcsr() | 0x8040);
#elif defined(__aarch64__)
			uint64_t flags;
			__asm__ __volatile__("mrs %0, fpcr" : "=r" (flags));
			__asm__ __volatile__("msr fpcr, %0" :: "r" (flags | 0x1000000));
#elif defined(__arm__) && !defined(__SOFTFP__)
			uint32_t flags;
			__asm__ __volatile__("vmrs %0, fpscr" : "=r" (flags));
			__asm__ __volatile__("vmsr fpscr, %0" :: "r" (flags | 0x1000000));
#endif
		}

		while (running.load(std::memory_order_acquire))
		{
			semFinishedPost();
			semStartWait();

			if (!running.load(std::memory_order_acquire))
				break;

			const uint32_t n = frames.load(std::memory_order_relaxed);

			if (n == 0 || n > bufferSize)
				continue;

			pthread_mutex_lock(&mutexI);
			std::memcpy(tmp, bufferedInput, sizeof(float) * n);
			pthread_mutex_unlock(&mutexI);

			NeuralAudio::NeuralModel* const model =
				requestedModel.load(std::memory_order_acquire);

			// publish what we are about to touch, so a free can wait on it
			inUseModel.store(model, std::memory_order_release);

			if (model != nullptr)
				model->Process(tmp, tmp, (int)n);
			// else: leave tmp untouched, i.e. pass the audio through

			inUseModel.store(nullptr, std::memory_order_release);

			pthread_mutex_lock(&mutexO);
			std::memcpy(bufferedOutput, tmp, sizeof(float) * n);
			pthread_mutex_unlock(&mutexO);
		}

		delete[] tmp;
	}
};

#else // !NAM_BUFFERED_SUPPORTED

// Windows: no worker thread. The `buffered` port still exists so the plugin's
// interface stays identical everywhere, it just never engages.
class BufferedModel
{
public:
	bool isRunning() const noexcept { return false; }
	void setBufferSize(uint32_t) {}
	void start() {}
	void stop() {}
	void setModel(NeuralAudio::NeuralModel*) noexcept {}
	void waitForModelRelease(NeuralAudio::NeuralModel*) const noexcept {}
	void reset() noexcept {}
	bool process(float*, uint32_t) noexcept { return false; }
};

#endif

}
