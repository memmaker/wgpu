//go:build !(js && wasm)

package track

import "testing"

// A released scope must come back empty: a use left over from the last
// command buffer would be a false conflict or barrier in the next.
func TestScopeReuseIsClean(t *testing.T) {
	const index = 100
	b := &BufferUsageScope{metadata: NewResourceMetadata()}
	if err := b.SetUsage(index, BufferUsesCopyDst); err != nil {
		t.Fatal(err)
	}
	b.Clear()
	if b.IsUsed(index) || b.GetUsage(index) != BufferUsesNone {
		t.Error("buffer still used after Clear")
	}
	if err := b.SetUsage(index, BufferUsesVertex); err != nil || b.GetUsage(index) != BufferUsesVertex {
		t.Errorf("usage %v, %v; want vertex only", b.GetUsage(index), err)
	}
	if err := b.SetUsage(index+1, BufferUsesIndex); err != nil || b.IsUsed(index-1) {
		t.Errorf("growing a cleared scope: %v, neighbour used %v", err, b.IsUsed(index-1))
	}

	x := &TextureUsageScope{metadata: NewResourceMetadata()}
	if err := x.SetUsage(index, TextureUsesColorTarget); err != nil {
		t.Fatal(err)
	}
	x.Clear()
	if !x.IsEmpty() || x.IsUsed(index) {
		t.Error("texture still used after Clear")
	}
	if err := x.SetUsage(index, TextureUsesResource); err != nil || x.GetUsage(index) != TextureUsesResource {
		t.Errorf("usage %v, %v; want resource only", x.GetUsage(index), err)
	}
}
