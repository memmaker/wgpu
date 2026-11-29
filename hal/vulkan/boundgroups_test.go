package vulkan

import (
	"testing"

	"github.com/gogpu/wgpu/hal/vulkan/vk"
)

// A pass keeps its bind groups by index, with their own copy of the
// offsets, so SetPipeline can bind those set before it.
func TestBoundGroups(t *testing.T) {
	var g boundGroups
	a, b := &BindGroup{}, &BindGroup{}
	offs := []uint32{256}
	g.set(2, a, offs)
	offs[0] = 0 // the caller reuses its slice (VoxelLib's dynOffset)
	if len(g) != 3 || g[0].bg != nil || g[2].bg != a || g[2].offsets[0] != 256 {
		t.Fatalf("after set(2): %+v", g)
	}
	g.set(2, b, nil)
	if g[2].bg != b || len(g[2].offsets) != 0 {
		t.Fatalf("replaced group 2: %+v", g[2])
	}
}

// A group binds only through a pipeline layout with its set layout at its
// index: by definition, not by handle (two identical layouts are
// compatible), and never at an index the layout lacks.
func TestBoundGroupsTakes(t *testing.T) {
	uni := setLayoutKeyOf([]vk.DescriptorSetLayoutBinding{{Binding: 0, DescriptorType: vk.DescriptorTypeUniformBufferDynamic, DescriptorCount: 1}})
	tex := setLayoutKeyOf([]vk.DescriptorSetLayoutBinding{{Binding: 1, DescriptorType: vk.DescriptorTypeSampler, DescriptorCount: 1}, {Binding: 0, DescriptorType: vk.DescriptorTypeSampledImage, DescriptorCount: 1}})
	texAgain := setLayoutKeyOf([]vk.DescriptorSetLayoutBinding{{Binding: 0, DescriptorType: vk.DescriptorTypeSampledImage, DescriptorCount: 1}, {Binding: 1, DescriptorType: vk.DescriptorTypeSampler, DescriptorCount: 1}})
	if tex != texAgain || tex == uni {
		t.Fatalf("keys: %q %q %q", uni, tex, texAgain)
	}
	var g boundGroups
	g.set(0, &BindGroup{layout: uni}, []uint32{256})
	g.set(1, &BindGroup{layout: tex}, nil)
	g.set(2, &BindGroup{layout: uni}, nil) // an instanced pipeline's group 2
	item := []setLayoutKey{uni, texAgain}  // takes groups 0 and 1 only
	for i, want := range []bool{true, true, false, false} {
		if got := g.takes(item, uint32(i)); got != want {
			t.Errorf("group %d: takes %v, want %v", i, got, want)
		}
	}
	if g.takes([]setLayoutKey{tex}, 0) {
		t.Error("group 0 taken through another set layout")
	}
}
