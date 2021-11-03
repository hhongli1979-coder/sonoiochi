#include "export.hpp"

class ExportConv : public Export {
 public:
  explicit ExportConv(Export *exp) { this->common_ = exp->common(); }
  void MakeEntry(EXPR *expr) override;

 private:
  std::unique_ptr<mindspore::schema::CNodeT> CreateNode(Node *node, std::vector<uint32_t> inputIndex,
                                                        std::vector<uint32_t> outputIndex) override;
};