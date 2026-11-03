//go:build (windows || linux) && !(js && wasm)

package gles

import (
	"unsafe"

	"github.com/gogpu/wgpu/hal"
	"github.com/gogpu/wgpu/hal/gles/gl"
)

// allocLayered allocates every mip level of an array or 3D texture (the
// texture is bound to target). An array keeps its layer count at every
// level, a 3D texture halves its depth.
func allocLayered(glCtx *gl.Context, target uint32, internalFormat, format, dataType uint32, size hal.Extent3D, mips uint32) {
	for level := uint32(0); level < mips; level++ {
		depth := int32(size.DepthOrArrayLayers)
		if target == gl.TEXTURE_3D {
			depth = maxInt32(1, depth>>level)
		}
		glCtx.TexImage3D(target, int32(level), int32(internalFormat),
			maxInt32(1, int32(size.Width>>level)), maxInt32(1, int32(size.Height>>level)), depth,
			0, format, dataType, nil)
	}
}

// uploadTexture writes a box of one mip level of tex from pixels, a client
// pointer or, with a GL_PIXEL_UNPACK_BUFFER bound, an offset into it. Rows are
// bytesPerRow apart and images (layers, slices) rowsPerImage rows apart; 0
// means tightly packed. The texture is left unbound.
func uploadTexture(glCtx *gl.Context, tex *Texture, mip uint32, origin hal.Origin3D, size hal.Extent3D, bytesPerRow, rowsPerImage uint32, pixels unsafe.Pointer) {
	if size.Width == 0 || size.Height == 0 || size.DepthOrArrayLayers == 0 {
		return
	}
	_, format, dataType := textureFormatToGL(tex.format)
	texel := tex.format.BlockCopySize()
	rowLength := int32(0)
	if texel > 0 && bytesPerRow > 0 && bytesPerRow%texel == 0 && bytesPerRow/texel != size.Width {
		rowLength = int32(bytesPerRow / texel)
	}
	imageHeight := int32(0)
	if rowsPerImage > 0 && rowsPerImage != size.Height {
		imageHeight = int32(rowsPerImage)
	}
	glCtx.PixelStorei(gl.UNPACK_ALIGNMENT, 1)
	glCtx.PixelStorei(gl.UNPACK_ROW_LENGTH, rowLength)
	glCtx.PixelStorei(gl.UNPACK_IMAGE_HEIGHT, imageHeight)

	glCtx.BindTexture(tex.target, tex.id)
	x, y, w, h := int32(origin.X), int32(origin.Y), int32(size.Width), int32(size.Height)
	switch tex.target {
	case gl.TEXTURE_2D_ARRAY, gl.TEXTURE_3D:
		glCtx.TexSubImage3D(tex.target, int32(mip), x, y, int32(origin.Z), w, h, int32(size.DepthOrArrayLayers),
			format, dataType, pixels)
	case gl.TEXTURE_CUBE_MAP: // one face per layer
		stride := uintptr(bytesPerRow)
		if stride == 0 {
			stride = uintptr(size.Width * texel)
		}
		rows := uintptr(rowsPerImage)
		if rows == 0 {
			rows = uintptr(size.Height)
		}
		for i := uint32(0); i < size.DepthOrArrayLayers; i++ {
			glCtx.TexSubImage2D(gl.TEXTURE_CUBE_MAP_POSITIVE_X+origin.Z+i, int32(mip), x, y, w, h,
				format, dataType, unsafe.Add(pixels, uintptr(i)*rows*stride))
		}
	default:
		glCtx.TexSubImage2D(tex.target, int32(mip), x, y, w, h, format, dataType, pixels)
	}
	glCtx.BindTexture(tex.target, 0)

	glCtx.PixelStorei(gl.UNPACK_ALIGNMENT, 4)
	glCtx.PixelStorei(gl.UNPACK_ROW_LENGTH, 0)
	glCtx.PixelStorei(gl.UNPACK_IMAGE_HEIGHT, 0)
}

// writeTexture is Queue.WriteTexture on the locked context.
func writeTexture(glCtx *gl.Context, dst *hal.ImageCopyTexture, data []byte, layout *hal.ImageDataLayout, size *hal.Extent3D) {
	tex := dst.Texture.(*Texture)
	if uint64(len(data)) <= layout.Offset {
		return
	}
	glCtx.BindBuffer(gl.PIXEL_UNPACK_BUFFER, 0) // pixels is a client pointer
	uploadTexture(glCtx, tex, dst.MipLevel, dst.Origin, *size, layout.BytesPerRow, layout.RowsPerImage,
		unsafe.Pointer(&data[layout.Offset]))
	untrackTexture()
}
