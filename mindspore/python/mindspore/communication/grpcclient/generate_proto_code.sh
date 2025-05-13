#!/bin/bash

# proto文件存放路径以及生成的代码存放路径
PROTO_DIR=$(dirname "$0")

generate_proto() {
  echo "Generating gRPC code from proto files in $PROTO_DIR..."

  find "$PROTO_DIR" -name "*.proto" | while read -r PROTO_FILE; do
    echo "Processing $PROTO_FILE..."

    python3 -m grpc_tools.protoc -I"$PROTO_DIR" --python_out="$PROTO_DIR" --grpc_python_out="$PROTO_DIR" "$PROTO_FILE"

    if [ $? -eq 0 ]; then
      echo "gRPC code generated successfully for $PROTO_FILE."
      find $PROTO_DIR -name '*_pb2_grpc.py' -exec sed -i 's/import \(.*\)_pb2 as \(.*\)/from . import \1_pb2 as \2/g' {} +
    else
      echo "Failed to generate gRPC code for $PROTO_FILE."
      echo "Please make sure your have grpcio and grpcio-tools!"
      exit 1
    fi
  done

  echo "Generate proto code successfully."
}

generate_proto