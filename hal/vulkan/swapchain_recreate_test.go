//go:build !(js && wasm)

// Copyright 2026 The GoGPU Authors
// SPDX-License-Identifier: MIT

package vulkan

import (
	"testing"

	"github.com/gogpu/wgpu/hal/vulkan/vk"
)

// TestSwapchainTeardownDropsFramebuffers: destroying a swapchain drops the
// cached framebuffers built on its image views and keeps the others. A
// recreated swapchain's views can reuse the freed handles; a stale cache hit
// handed vkCmdBeginRenderPass destroyed views (an access violation on AMD).
func TestSwapchainTeardownDropsFramebuffers(t *testing.T) {
	cmds := &vk.Commands{}
	device := &Device{cmds: cmds, renderPassCache: NewRenderPassCache(0, cmds)}
	const swapView, otherView, depthView = vk.ImageView(0x10), vk.ImageView(0x20), vk.ImageView(0x30)
	key := func(views ...vk.ImageView) FramebufferKey {
		k := FramebufferKey{RenderPass: 1, ViewCount: len(views), Width: 1280, Height: 720}
		copy(k.Views[:], views)
		return k
	}
	withSwap, withoutSwap := key(swapView, depthView), key(otherView, depthView)
	cache := device.renderPassCache
	cache.framebuffers[withSwap] = 1
	cache.framebuffers[withoutSwap] = 2

	sc := &Swapchain{device: device, handle: 1, imageViews: []vk.ImageView{swapView}}
	if err := sc.destroyResourcesAfterIdle(); err != nil {
		t.Fatal(err)
	}
	if _, ok := cache.framebuffers[withSwap]; ok {
		t.Error("the framebuffer on the destroyed swapchain view is still cached")
	}
	if _, ok := cache.framebuffers[withoutSwap]; !ok {
		t.Error("a framebuffer on other views was dropped")
	}
}

// TestSwapchainImageCount: at least three images (Rust wgpu's default), one
// more than the surface's minimum where that is higher, within its maximum;
// GOGPU_VK_IMAGES overrides.
func TestSwapchainImageCount(t *testing.T) {
	for _, c := range []struct {
		min, max uint32
		override string
		want     uint32
	}{
		{1, 16, "", 3}, // Radeon HD 8280E, Windows 7
		{2, 8, "", 3},
		{3, 0, "", 4}, // no maximum
		{1, 2, "", 2},
		{1, 16, "2", 2},
		{3, 8, "1", 3},
		{1, 4, "6", 4},
		{1, 16, "x", 3},
	} {
		caps := vk.SurfaceCapabilitiesKHR{MinImageCount: c.min, MaxImageCount: c.max}
		if got := swapchainImageCount(caps, c.override); got != c.want {
			t.Errorf("min %d max %d override %q: %d images, want %d", c.min, c.max, c.override, got, c.want)
		}
	}
}
