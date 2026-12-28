//go:build !(js && wasm)

package vk

import "testing"

// TestCommandsAllocateNothing: a command's parameters stay on the stack
// (call). Through ffi.CallFunction itself each one was moved to the heap as
// the command was entered, also where the driver has no such command, which
// is what this test calls: nine allocations for vkCmdBindDescriptorSets.
func TestCommandsAllocateNothing(t *testing.T) {
	var c Commands // no driver: every command returns before its call
	var set DescriptorSet
	var buf Buffer
	var off DeviceSize
	for name, cmd := range map[string]func(){
		"CmdBindDescriptorSets":  func() { c.CmdBindDescriptorSets(0, PipelineBindPointGraphics, 0, 0, 1, &set, 0, nil) },
		"CmdBindVertexBuffers":   func() { c.CmdBindVertexBuffers(0, 0, 1, &buf, &off) },
		"CmdDrawIndexedIndirect": func() { c.CmdDrawIndexedIndirect(0, 0, 0, 1, 20) },
		"CmdSetScissor":          func() { c.CmdSetScissor(0, 0, 1, &Rect2D{}) },
	} {
		if n := testing.AllocsPerRun(100, cmd); n != 0 {
			t.Errorf("%s: %v allocations a call, want none", name, n)
		}
	}
}
