#pragma once

#include <pthread.h>

#include <cerrno>
#include <deque>
#include <ctime>

template <typename T>
class ThreadQueue {
public:
    ThreadQueue(size_t capacity) : capacity_(capacity), closed_(false) {
        pthread_mutex_init(&mutex_, nullptr);
        pthread_cond_init(&condition_, nullptr);
    }

    ~ThreadQueue() {
        pthread_cond_destroy(&condition_);
        pthread_mutex_destroy(&mutex_);
    }

    void push(T item) {
        pthread_mutex_lock(&mutex_);
        if (closed_) {
            pthread_mutex_unlock(&mutex_);
            return;
        }
        if (items_.size() >= capacity_) {
            items_.pop_front();
        }
        items_.push_back(item);
        pthread_cond_signal(&condition_);
        pthread_mutex_unlock(&mutex_);
    }

    bool pop(T& item) {
        pthread_mutex_lock(&mutex_);
        while (items_.empty() && !closed_) {
            pthread_cond_wait(&condition_, &mutex_);
        }
        if (items_.empty() && closed_) {
            pthread_mutex_unlock(&mutex_);
            return false;
        }
        item = items_.front();
        items_.pop_front();
        pthread_mutex_unlock(&mutex_);
        return true;
    }

    bool tryPop(T& item) {
        pthread_mutex_lock(&mutex_);
        if (items_.empty()) {
            pthread_mutex_unlock(&mutex_);
            return false;
        }
        item = items_.front();
        items_.pop_front();
        pthread_mutex_unlock(&mutex_);
        return true;
    }

    bool timedPop(T& item, int timeout_ms) {
        struct timespec deadline {};
        clock_gettime(CLOCK_REALTIME, &deadline);
        deadline.tv_sec += timeout_ms / 1000;
        deadline.tv_nsec += (timeout_ms % 1000) * 1000000L;
        if (deadline.tv_nsec >= 1000000000L) {
            deadline.tv_sec++;
            deadline.tv_nsec -= 1000000000L;
        }

        pthread_mutex_lock(&mutex_);
        while (items_.empty() && !closed_) {
            int result = pthread_cond_timedwait(&condition_, &mutex_, &deadline);
            if (result == ETIMEDOUT) {
                pthread_mutex_unlock(&mutex_);
                return false;
            }
        }
        if (items_.empty() && closed_) {
            pthread_mutex_unlock(&mutex_);
            return false;
        }
        item = items_.front();
        items_.pop_front();
        pthread_mutex_unlock(&mutex_);
        return true;
    }

    void shutdown() {
        pthread_mutex_lock(&mutex_);
        closed_ = true;
        pthread_cond_broadcast(&condition_);
        pthread_mutex_unlock(&mutex_);
    }

    bool closed() {
        pthread_mutex_lock(&mutex_);
        bool result = closed_;
        pthread_mutex_unlock(&mutex_);
        return result;
    }

private:
    std::deque<T> items_;
    size_t capacity_;
    pthread_mutex_t mutex_;
    pthread_cond_t condition_;
    bool closed_;
};
