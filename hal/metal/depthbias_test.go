// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build darwin && !(js && wasm)

package metal_test

import (
	"context"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
	_ "github.com/gogpu/wgpu/hal/metal"
)

const biasShader = `
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.5, 1.0);
}
@fragment
fn fs_red() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
@fragment
fn fs_green() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }
`

// TestMetalDepthBias draws green over red at the same depth: a negative
// bias brings it in front (compare Less), a positive one puts it behind
// (LessEqual). setDepthBias:slopeScale:clamp: takes floats, which travel in
// other registers than integers.
func TestMetalDepthBias(t *testing.T) {
	for _, tc := range []struct {
		name    string
		bias    int32
		compare gputypes.CompareFunction
		green   bool
	}{
		{"nearer", -16, gputypes.CompareFunctionLess, true},
		{"none", 0, gputypes.CompareFunctionLess, false},
		{"farther", 16, gputypes.CompareFunctionLessEqual, false},
		{"none or equal", 0, gputypes.CompareFunctionLessEqual, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := drawBiased(t, tc.bias, tc.compare); got != tc.green {
				t.Errorf("bias %d: green in front %v, want %v", tc.bias, got, tc.green)
			}
		})
	}
}

// drawBiased reports whether the biased green triangle shows over the red.
func drawBiased(t *testing.T, bias int32, compare gputypes.CompareFunction) bool {
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	instance, err := wgpu.CreateInstance(&wgpu.InstanceDescriptor{Backends: wgpu.BackendsPrimary})
	if err != nil {
		t.Skipf("CreateInstance: %v", err)
	}
	defer instance.Release()
	adapter, err := instance.RequestAdapter(nil)
	if err != nil {
		t.Skipf("RequestAdapter: %v", err)
	}
	defer adapter.Release()
	if b := adapter.Info().Backend; b != gputypes.BackendMetal {
		t.Skipf("adapter backend %v", b)
	}
	device, err := adapter.RequestDevice(nil)
	must(err)
	defer device.Release()
	shader, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{WGSL: biasShader})
	must(err)
	defer shader.Release()
	pl, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{})
	must(err)
	defer pl.Release()

	pipeline := func(fs string, compare gputypes.CompareFunction, bias int32) *wgpu.RenderPipeline {
		p, err := device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
			Layout: pl,
			Vertex: wgpu.VertexState{Module: shader, EntryPoint: "vs_main"},
			Fragment: &wgpu.FragmentState{Module: shader, EntryPoint: fs,
				Targets: []gputypes.ColorTargetState{{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}}},
			Primitive: gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList, CullMode: gputypes.CullModeNone},
			DepthStencil: &wgpu.DepthStencilState{Format: gputypes.TextureFormatDepth32Float, DepthWriteEnabled: true,
				DepthCompare: compare, DepthBias: bias},
			Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
		})
		must(err)
		return p
	}
	red := pipeline("fs_red", gputypes.CompareFunctionLess, 0)
	defer red.Release()
	green := pipeline("fs_green", compare, bias)
	defer green.Release()

	const size = 64 // a row of 256 bytes
	target := func(f gputypes.TextureFormat, usage gputypes.TextureUsage) (*wgpu.Texture, *wgpu.TextureView) {
		tex, err := device.CreateTexture(&wgpu.TextureDescriptor{
			Size: wgpu.Extent3D{Width: size, Height: size, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1,
			Dimension: gputypes.TextureDimension2D, Format: f, Usage: gputypes.TextureUsageRenderAttachment | usage,
		})
		must(err)
		view, err := device.CreateTextureView(tex, nil)
		must(err)
		return tex, view
	}
	color, colorView := target(gputypes.TextureFormatRGBA8Unorm, gputypes.TextureUsageCopySrc)
	defer color.Release()
	defer colorView.Release()
	depth, depthView := target(gputypes.TextureFormatDepth32Float, 0)
	defer depth.Release()
	defer depthView.Release()

	enc, err := device.CreateCommandEncoder(&wgpu.CommandEncoderDescriptor{})
	must(err)
	rp, err := enc.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{{View: colorView, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore}},
		DepthStencilAttachment: &wgpu.RenderPassDepthStencilAttachment{View: depthView, DepthLoadOp: gputypes.LoadOpClear,
			DepthStoreOp: gputypes.StoreOpStore, DepthClearValue: 1},
	})
	must(err)
	for _, p := range []*wgpu.RenderPipeline{red, green} {
		rp.SetPipeline(p)
		rp.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
	}
	must(rp.End())
	staging, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: size * size * 4, Usage: gputypes.BufferUsageMapRead | gputypes.BufferUsageCopyDst})
	must(err)
	defer staging.Release()
	enc.CopyTextureToBuffer(color, staging, []wgpu.BufferTextureCopy{{
		BufferLayout: wgpu.ImageDataLayout{BytesPerRow: size * 4, RowsPerImage: size},
		TextureBase:  wgpu.ImageCopyTexture{Texture: color},
		Size:         wgpu.Extent3D{Width: size, Height: size, DepthOrArrayLayers: 1},
	}})
	cb, err := enc.Finish()
	must(err)
	_, err = device.Queue().Submit(cb)
	must(err)
	must(staging.Map(context.Background(), wgpu.MapModeRead, 0, size*size*4))
	defer staging.Unmap()
	rng, err := staging.MappedRange(0, size*size*4)
	must(err)
	px := rng.Bytes()[4*(size*size/2+size/2):]
	if px[0] < 128 && px[1] < 128 {
		t.Fatalf("nothing drawn: %v", px[:4])
	}
	return px[1] > 128
}
