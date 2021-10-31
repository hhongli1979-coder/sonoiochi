class ExportConv:public Export {
    public:
    explicit ExportConv()
    private:
    std::unique_ptr<schema::CNodeT> CreateNode(Node *node,std::vector<uint32_t> inputIndex, std::vector<uint32_t> outputIndex,const std::unique_ptr<schema::Primitive> &prim) overide;
    std::unique_ptr<schema::Primitive> CreatePrimitive(Node *node) overide;
    void Export::MakeEntry(EXPR *expr) overide;
    Export *parent;

}