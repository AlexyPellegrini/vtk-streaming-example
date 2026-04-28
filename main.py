from vtkmodules.vtkCommonCore import vtkObject, vtkUnsignedCharArray
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkRenderer, vtkRenderWindow, vtkRenderWindowInteractor, vtkWindowToImageFilter, vtkTextActor
from vtkmodules.vtkFiltersSources import vtkCylinderSource
from vtkmodules.vtkIOImage import vtkJPEGWriter

# VTKEncode classes
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtk_streaming.vtkStreamingEncode import vtkVideoEncoder
from vtk_streaming.vtkStreamingNvEncode import vtkNvEncoderGL
from vtk_streaming.vtkStreamingVpxEncode import vtkVpxEncoder
from vtk_streaming.vtkStreamingOpenGL2 import vtkOpenGLVideoFrame
from vtk_streaming.vtkStreamingCore import VTKVC_H264, VTKVC_H265, VTKVC_VP9, VTKPF_IYUV, vtkCompressedVideoPacket
from vtkmodules.util.misc import calldata_type
from vtkmodules.util.vtkConstants import VTK_OBJECT

import copy

import asyncio
import websockets

background_tasks = set()

async def push_data(websocket, data):
    #print(f"-- Encoded {len(data)} bytes of h264 video!")
    await websocket.send(data)

async def main_loop(websocket):
    # Rendering pipeline
    cyl = vtkCylinderSource()
    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(cyl.GetOutputPort())
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.RotateX(30.0)
    actor.RotateY(-45.0)
    ta = vtkTextActor()
    ta.SetInput("Frame #0")
    ta.GetTextProperty().SetColor(0.5, 1.0, 0.0)
    ta.SetDisplayPosition(50, 50)
    ta.GetTextProperty().SetFontSize(32)
    ren = vtkRenderer()
    ren.AddActor(actor)
    ren.AddActor(ta)
    ren.SetBackground(0.1, 0.2, 0.4)
    win = vtkRenderWindow()
    win.AddRenderer(ren)
    width, height = 641, 953 # size of video frames will likely be aligned to some value such as %4 or %8
    win.SetSize(width, height)
    iren = vtkRenderWindowInteractor()
    iren.SetRenderWindow(win)
    iren.Initialize()
    iren.Render()

    # Encoder takes the window to get the OpenGL context from it
    encoder: vtkVideoEncoder = None
    if vtkNvEncoderGL.CheckAvailability():
        encoder = vtkNvEncoderGL()
        encoder.SetCodec(VTKVC_H264)
        print("Using H264 through NVENC")
    else:
        encoder = vtkVpxEncoder()
        encoder.SetCodec(VTKVC_VP9)
        print("Using VP9 through libvpx")
        
    encoder.SetGraphicsContext(win)
    encoder.SetWidth(width) # to handle in resize event!
    encoder.SetHeight(height)
    encoder.SetInputPixelFormat(VTKPF_IYUV)

    # This is used to copy the framebuffer of the window to a NVENC shared-texture
    picture = vtkOpenGLVideoFrame()
    picture.SetContext(win)
    picture.SetWidth(width) # to handle in resize event!
    picture.SetHeight(height)
    picture.SetPixelFormat(VTKPF_IYUV)
    picture.AllocateDataStore()

    # You will receive video packets through this callback
    @calldata_type(VTK_OBJECT)
    def receive_data(_obj: vtkVideoEncoder, _ev: int, data: vtkCompressedVideoPacket):
        frame_data: vtkUnsignedCharArray = data.GetData()
        raw_bytes = vtk_to_numpy(frame_data).tobytes()
        task = asyncio.create_task(push_data(websocket, raw_bytes))
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)
    encoder.AddObserver(vtkVideoEncoder.EncodedVideoChunkEvent, receive_data)

    # We have logic to insert in rendering loop,
    # Depending on the application and used GUI etc, this might differ.
    frame_id = 0
    while True:
        ta.SetInput(f"Frame #{frame_id}")
        frame_id += 1
        ren.GetActiveCamera().Azimuth(1)

        # Render current frame
        iren.ProcessEvents()
        iren.Render()
        #print("Capture")
        # Capture last framebuffer
        picture.Capture(win)
        #print("Encoding")
        # Encode using choosen backend, this may invoke EncodedVideoChunkEvent any number of times
        encoder.Encode(picture)
        await asyncio.sleep(0.001)
    
    # In a real application this should be called on exit
    # this example is simply killed by user with ctrl+c
    enc.Drain()
    enc.Shutdown()


async def main():
    async with websockets.serve(main_loop, "localhost", 8081):
        await asyncio.Future()  # Run forever


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nServer stopped.")