D:\MindSpore\thirdParty\protobuf_3.13.0_658c4fae89080bd96c52c0adab68f106ddf2107a0d213d985273d52a06657bda\bin\protoc --cpp_out=dllexport_decl=PROTO_DLL_EXPORT:. *.proto
cd D:/VSProject/proto
echo Start build at: %date% %time%
set startS=%time%
SET BASE_PATH=%CD%
REM 工程文件的目录
SET BUILD_PATH=%BASE_PATH%/build
IF NOT EXIST "%BUILD_PATH%" ( md "build" )
cd build
set build_type=Release
REM ../ 表示上层目录的CMakeListS.txt
cmake -DCMAKE_BUILD_TYPE=%build_type% -G "Visual Studio 16 2019" -A x64 ../
REM --target ALL_BUILD 表示生成工程文件 --build . --config %build_type%表示执行编译

cmake --build . --config %build_type% --target ALL_BUILD
echo "start build"
%BUILD_PATH%/Release/Main.exe
cd ..
set endS=%time%
echo end build at: %date% %time% , cost : %endS%-%startS%
pause