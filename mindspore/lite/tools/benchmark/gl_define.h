#ifndef GL_DEFINE__H
#define GL_DEFINE__H

#define OPEN_GL_CHECK_ERROR

#ifdef OPEN_GL_CHECK_ERROR
#define OPENGL_CHECK_ERROR                                         \
    {                                                              \
        GLenum error = glGetError();                               \
        if (GL_NO_ERROR != error) {                                \
            MS_LOG(ERROR) << "ERR CHECK Fail, error = " << error;  \
            return 0;                                             \
        }                                                          \
        MS_ASSERT(GL_NO_ERROR == error);                        \
    }
#else
#define OPENGL_CHECK_ERROR
#endif

#endif
