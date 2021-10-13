#ifndef __OPENGL_RUNTIME__H
#define __OPENGL_RUNTIME__H

#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <GLES3/gl32.h>
#include "src/common/log_adapter.h"
//#include "tools/benchmark/benchmark.h"

namespace mindspore {
namespace OpenGL {
class OpenGLRuntime {
   public:
    OpenGLRuntime();
    virtual ~OpenGLRuntime();

    bool Init();

    static GLuint LoadShader(GLenum shaderType, const char *pSource);
    static GLuint CreateComputeProgram(const char *pComputeSource);

    // int CopyBufferToImage();
    // int CopyImageToBuffer();
    // int CopyHostToDeviceBuffer();
    // int CopyDeviceBufferToHost();
    // int CopyDeviceToHostImage();

    EGLContext m_context;
    EGLDisplay m_display;
    EGLSurface m_surface;
};
}  // namespace OpenGL
}  // namespace PanNN

#endif  // __OPENCL_RUNTIME_H
