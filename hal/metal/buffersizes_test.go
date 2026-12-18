// Copyright 2025 The GoGPU Authors
// SPDX-License-Identifier: MIT

//go:build darwin && !(js && wasm)

package metal_test

import (
	"context"
	"encoding/binary"
	"math"
	"testing"

	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
	_ "github.com/gogpu/wgpu/hal/metal"
)

const pullShader = `
@group(0) @binding(0) var<storage, read> pos: array<vec4<f32>>;
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> { return pos[i]; }
@fragment
fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.0, 1.0, 0.0, 1.0); }
`

// otherShader binds a second buffer, at the slot after pullShader's.
const otherShader = `
@group(0) @binding(0) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> other: array<u32>;
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(2.0, 2.0, f32(other[0]), 1.0) + pos[i]; // off screen
}
@fragment
fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
`

// TestMetalRenderBufferSizes pulls a triangle's vertices from a runtime-sized
// storage array (naga bounds-checks each read against `_buffer_sizes`) in a
// pass where a draw before it bound a 16-byte-headed buffer at the next buffer
// slot. The render path left `_buffer_sizes` unbound, so the Metal compiler
// put it at that slot: the array's length read as 1 and vertices 1 and 2 as
// zero, so the triangle drew nothing.
func TestMetalRenderBufferSizes(t *testing.T) {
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

	storage := gputypes.BindGroupLayoutEntry{Visibility: gputypes.ShaderStageVertex,
		Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeReadOnlyStorage}}
	one, two := storage, storage
	two.Binding = 1
	layout := func(entries ...gputypes.BindGroupLayoutEntry) (*wgpu.BindGroupLayout, *wgpu.PipelineLayout) {
		bgl, err := device.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Entries: entries})
		must(err)
		pl, err := device.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{BindGroupLayouts: []*wgpu.BindGroupLayout{bgl}})
		must(err)
		return bgl, pl
	}
	pullBGL, pullPL := layout(one)
	defer pullBGL.Release()
	defer pullPL.Release()
	bothBGL, bothPL := layout(one, two)
	defer bothBGL.Release()
	defer bothPL.Release()

	pipeline := func(pl *wgpu.PipelineLayout, wgsl string) *wgpu.RenderPipeline {
		shader, err := device.CreateShaderModule(&wgpu.ShaderModuleDescriptor{WGSL: wgsl})
		must(err)
		defer shader.Release()
		p, err := device.CreateRenderPipeline(&wgpu.RenderPipelineDescriptor{
			Layout: pl,
			Vertex: wgpu.VertexState{Module: shader, EntryPoint: "vs_main"},
			Fragment: &wgpu.FragmentState{Module: shader, EntryPoint: "fs_main",
				Targets: []gputypes.ColorTargetState{{Format: gputypes.TextureFormatRGBA8Unorm, WriteMask: gputypes.ColorWriteMaskAll}}},
			Primitive:   gputypes.PrimitiveState{Topology: gputypes.PrimitiveTopologyTriangleList, CullMode: gputypes.CullModeNone},
			Multisample: gputypes.MultisampleState{Count: 1, Mask: 0xFFFFFFFF},
		})
		must(err)
		return p
	}
	pull := pipeline(pullPL, pullShader)
	defer pull.Release()
	both := pipeline(bothPL, otherShader)
	defer both.Release()

	buffer := func(words ...float32) *wgpu.Buffer {
		b, err := device.CreateBuffer(&wgpu.BufferDescriptor{Size: uint64(4 * len(words)),
			Usage: gputypes.BufferUsageStorage | gputypes.BufferUsageCopyDst})
		must(err)
		data := make([]byte, 0, 4*len(words))
		for _, w := range words {
			data = binary.LittleEndian.AppendUint32(data, math.Float32bits(w))
		}
		must(device.Queue().WriteBuffer(b, 0, data))
		return b
	}
	tri := buffer(-1, -1, 0.5, 1, 3, -1, 0.5, 1, -1, 3, 0.5, 1) // covers the target
	defer tri.Release()
	small := buffer(math.Float32frombits(16), 0, 0, 0) // a first word of 16: one vec4
	defer small.Release()
	group := func(bgl *wgpu.BindGroupLayout, bufs ...*wgpu.Buffer) *wgpu.BindGroup {
		entries := make([]wgpu.BindGroupEntry, len(bufs))
		for i, b := range bufs {
			entries[i] = wgpu.BindGroupEntry{Binding: uint32(i), Buffer: b, Size: b.Size()}
		}
		g, err := device.CreateBindGroup(&wgpu.BindGroupDescriptor{Layout: bgl, Entries: entries})
		must(err)
		return g
	}
	pullGroup := group(pullBGL, tri)
	defer pullGroup.Release()
	bothGroup := group(bothBGL, tri, small)
	defer bothGroup.Release()

	const size = 64 // a row of 256 bytes
	color, err := device.CreateTexture(&wgpu.TextureDescriptor{
		Size: wgpu.Extent3D{Width: size, Height: size, DepthOrArrayLayers: 1}, MipLevelCount: 1, SampleCount: 1,
		Dimension: gputypes.TextureDimension2D, Format: gputypes.TextureFormatRGBA8Unorm,
		Usage: gputypes.TextureUsageRenderAttachment | gputypes.TextureUsageCopySrc,
	})
	must(err)
	defer color.Release()
	view, err := device.CreateTextureView(color, nil)
	must(err)
	defer view.Release()

	enc, err := device.CreateCommandEncoder(&wgpu.CommandEncoderDescriptor{})
	must(err)
	rp, err := enc.BeginRenderPass(&wgpu.RenderPassDescriptor{
		ColorAttachments: []wgpu.RenderPassColorAttachment{{View: view, LoadOp: gputypes.LoadOpClear, StoreOp: gputypes.StoreOpStore}},
	})
	must(err)
	rp.SetPipeline(both)
	rp.SetBindGroup(0, bothGroup, nil)
	rp.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
	rp.SetPipeline(pull)
	rp.SetBindGroup(0, pullGroup, nil)
	rp.Draw(gputypes.DrawArgs{VertexCount: 3, InstanceCount: 1})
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
	if px := rng.Bytes()[4*(size*size/2+size/2):]; px[1] < 128 {
		t.Fatalf("the pulled triangle drew nothing: centre %v", px[:4])
	}
}
