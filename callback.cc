    //=============== MSLITE打印算子输出 =================
    printf("[SSD] kernel name: %s, type: %s.\n", kernel->name().c_str(), kernel->type_str().c_str());
    static int g_count = 0;
    if (g_count++ < 3) {
      for (size_t i = 0; i < kernel->out_tensors().size(); i++) {
        printf("  output-%zu: ", i);
        auto tensor = kernel->out_tensors()[i];
        printf("format: %ld, dtype: %d ", tensor->format(), tensor->data_type());
        for (size_t j = 0; j < tensor->shape().size(); j++) {
          printf("shape: %d ", tensor->DimensionSize(j));
        }
        int len = tensor->ElementsNum();
        if (tensor->data_c() != nullptr) {
          printf("\n  output first 500: ");
          int end = MSMIN(len, 500);
          for (int j = 0; j < end; j++) {
            // printf("%x ", ((uint8_t *)in->data_c())[j]);
            if (tensor->data_type() == kNumberTypeFloat32) {
              printf("%f ", ((float *)tensor->data_c())[j]);
            } else if (tensor->data_type() == kNumberTypeFloat16) {
#ifdef ENABLE_NEON
              printf("%f ", ((float16_t *)tensor->data_c())[j]);
#endif
            } else if (tensor->data_type() == kNumberTypeInt32) {
              printf("%d ", ((int *)tensor->data_c())[j]);
            }
          }
          printf("\n  output last  500: ");
          int start = MSMAX(len - 500, 0);
          for (int j = start; j < len; j++) {
            // printf("%x ", ((uint8_t *)in->data_c())[j]);
            if (tensor->data_type() == kNumberTypeFloat32) {
              printf("%f ", ((float *)tensor->data_c())[j]);
            } else if (tensor->data_type() == kNumberTypeFloat16) {
#ifdef ENABLE_NEON
              printf("%f ", ((float16_t *)tensor->data_c())[j]);
#endif
            } else if (tensor->data_type() == kNumberTypeInt32) {
              printf("%d ", ((int *)tensor->data_c())[j]);
            }
          }
        }
        printf("\n");
      }
    }
    //================================



// 实时获取程序占用的内存，单位：kb
int GetPhysicalMemory() {
    FILE* file = fopen("/proc/self/status", "r");
    int result = -1;
    char line[128];
    while (fgets(line, 128, file) != nullptr) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            int len = strlen(line);
            const char* p = line;
            for (; std::isdigit(*p) == false; ++p) {}
            line[len - 3] = 0;
            result = atoi(p);
            break;
        }
    }
    fclose(file);
    return result;
}

std::ofstream ofile("mem.txt", std::ios::out | std::ios::trunc);
ofile << "mem: " << GetPhysicalMemory() << std::endl;
ofile.close();

