//go:build !(js && wasm)

// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"fmt"
	"sync"

	"github.com/gogpu/wgpu/hal"
	"github.com/gogpu/wgpu/hal/vulkan/vk"
)

// fencePool manages binary VkFences for Vulkan <1.2 where timeline semaphores
// are unavailable. Mirrors Rust wgpu-hal's FencePool pattern.
//
// Instead of a fixed 2-slot ring buffer, fencePool tracks per-submission fences
// with monotonic values. This enables fine-grained synchronization: the caller
// can wait for any specific submission rather than just the latest two frames.
//
// Fences are recycled into a free list after GPU completion to avoid repeated
// vkCreateFence/vkDestroyFence calls.
type fencePool struct {
	// mu guards the pool: submits, PollCompleted and waits (WriteTexture,
	// WriteBuffer) come from different goroutines.
	mu sync.Mutex

	// waiting counts the goroutines blocked on each fence outside mu;
	// maintain leaves such a fence active (unreset) until they return.
	waiting map[vk.Fence]int

	// active contains submitted fences awaiting GPU completion,
	// ordered by ascending value.
	active []fenceEntry

	// free contains recycled fences ready for reuse.
	free []vk.Fence

	// lastCompleted is the high watermark: largest submission value
	// known to be completed by the GPU.
	lastCompleted uint64
}

// fenceEntry pairs a monotonic submission value with the binary fence
// signaled on that submission.
type fenceEntry struct {
	value uint64   // Monotonic submission value
	fence vk.Fence // Binary fence signaled on this submission
}

// maintain performs a non-blocking poll of active fences, moving signaled
// fences to the free list and updating lastCompleted.
//
// This should be called periodically (e.g., at the start of wait or signal)
// to reclaim fences without blocking.
func (p *fencePool) maintain(cmds *vk.Commands, device vk.Device) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.maintainLocked(cmds, device)
}

// completed returns lastCompleted.
func (p *fencePool) completed() uint64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.lastCompleted
}

func (p *fencePool) maintainLocked(cmds *vk.Commands, device vk.Device) {
	n := 0
	for _, entry := range p.active {
		status := cmds.GetFenceStatus(device, entry.fence)
		if status == vk.Success && p.waiting[entry.fence] > 0 {
			// Signaled, but a waiter still holds it: count it done, recycle later.
			if entry.value > p.lastCompleted {
				p.lastCompleted = entry.value
			}
			p.active[n] = entry
			n++
		} else if status == vk.Success {
			// Fence is signaled: reset and recycle.
			_ = cmds.ResetFences(device, 1, &entry.fence)
			p.free = append(p.free, entry.fence)
			if entry.value > p.lastCompleted {
				p.lastCompleted = entry.value
			}
		} else {
			// Not signaled (NotReady or error): keep in active list.
			p.active[n] = entry
			n++
		}
	}
	p.active = p.active[:n]
}

// signal returns a fence to be passed to vkQueueSubmit for the given
// submission value. The fence is taken from the free list if available,
// otherwise a new one is created.
//
// Calls maintain() first to recycle signaled fences back to the free list.
// Without this, every submit allocates a new VkFence via vkCreateFence,
// causing unbounded growth of the active list. On NVIDIA Linux drivers,
// each VkFence consumes a file descriptor — ~1000 unrecycled fences
// exhaust the default FD limit and crash with VK_ERROR_OUT_OF_HOST_MEMORY.
//
// Matches Rust wgpu-hal Queue::submit (mod.rs:1293):
//
//	signal_fence.maintain(&self.device.raw)?;
//
// The caller must pass the returned fence to vkQueueSubmit. After the GPU
// signals it, maintain() or wait() will recycle it.
func (p *fencePool) signal(cmds *vk.Commands, device vk.Device, value uint64) (vk.Fence, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	// Recycle signaled fences before allocating. This keeps the free list
	// populated and prevents unbounded vkCreateFence calls.
	p.maintainLocked(cmds, device)

	var fence vk.Fence

	// Pop from free list if available.
	if n := len(p.free); n > 0 {
		fence = p.free[n-1]
		p.free = p.free[:n-1]
	} else {
		// Create a new unsignaled fence.
		createInfo := vk.FenceCreateInfo{
			SType: vk.StructureTypeFenceCreateInfo,
			Flags: 0,
		}
		result := cmds.CreateFence(device, &createInfo, nil, &fence)
		if result != vk.Success {
			return 0, fmt.Errorf("vulkan: fencePool: vkCreateFence failed: %d", result)
		}
	}

	p.active = append(p.active, fenceEntry{value: value, fence: fence})
	return fence, nil
}

// wait blocks until the GPU completes the submission with the given value.
// Returns immediately if the value is already known to be completed.
//
// timeoutNs is the timeout in nanoseconds for vkWaitForFences.
func (p *fencePool) wait(cmds *vk.Commands, device vk.Device, value uint64, timeoutNs uint64) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.waitLocked(cmds, device, value, timeoutNs)
}

// waitLocked is wait with mu held; it releases mu while it blocks.
func (p *fencePool) waitLocked(cmds *vk.Commands, device vk.Device, value uint64, timeoutNs uint64) error {
	// Fast path: already completed.
	if value <= p.lastCompleted {
		return nil
	}

	// Fast path: nothing submitted yet.
	if value == 0 {
		return nil
	}

	// Collect any newly completed fences without blocking.
	p.maintainLocked(cmds, device)
	if value <= p.lastCompleted {
		return nil
	}

	// Find the fence for the requested value in the active list, or the one
	// of the smallest value above it (multiple submissions sharing an epoch).
	var targetFence vk.Fence
	var targetValue uint64
	for _, entry := range p.active {
		if entry.value >= value && (targetFence == 0 || entry.value < targetValue) {
			targetFence, targetValue = entry.fence, entry.value
		}
	}

	if targetFence == 0 {
		// No active fence covers this value. It must have already completed
		// but lastCompleted was not updated (race with maintain). Treat as done.
		return nil
	}

	// Block without the lock, so submits and polls go on meanwhile; the
	// waiting count keeps maintain from resetting the fence under us.
	if p.waiting == nil {
		p.waiting = map[vk.Fence]int{}
	}
	p.waiting[targetFence]++
	p.mu.Unlock()
	result := cmds.WaitForFences(device, 1, &targetFence, vk.Bool32(vk.True), timeoutNs)
	p.mu.Lock()
	if p.waiting[targetFence]--; p.waiting[targetFence] == 0 {
		delete(p.waiting, targetFence)
	}
	switch result {
	case vk.Success:
		if targetValue > p.lastCompleted {
			p.lastCompleted = targetValue
		}
		// Recycle it and any other fences that completed while we waited.
		p.maintainLocked(cmds, device)
		return nil
	case vk.Timeout:
		return fmt.Errorf("vulkan: fencePool: wait timed out (value=%d)", value)
	case vk.ErrorDeviceLost:
		return hal.ErrDeviceLost
	default:
		return fmt.Errorf("vulkan: fencePool: vkWaitForFences failed: %d", result)
	}
}

// waitForLatest blocks until the GPU completes the highest active submission.
// Returns immediately if no submissions are active.
func (p *fencePool) waitForLatest(cmds *vk.Commands, device vk.Device, timeoutNs uint64) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.active) == 0 {
		return nil
	}

	// Find the highest active value.
	var maxValue uint64
	for _, entry := range p.active {
		if entry.value > maxValue {
			maxValue = entry.value
		}
	}

	return p.waitLocked(cmds, device, maxValue, timeoutNs)
}

// destroy releases all fences (both active and free) via vkDestroyFence.
// Must be called only after the GPU is idle (e.g., after vkDeviceWaitIdle).
func (p *fencePool) destroy(cmds *vk.Commands, device vk.Device) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, entry := range p.active {
		cmds.DestroyFence(device, entry.fence, nil)
	}
	p.active = nil

	for _, fence := range p.free {
		cmds.DestroyFence(device, fence, nil)
	}
	p.free = nil

	p.lastCompleted = 0
}
