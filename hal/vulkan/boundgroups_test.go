package vulkan

import "testing"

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
