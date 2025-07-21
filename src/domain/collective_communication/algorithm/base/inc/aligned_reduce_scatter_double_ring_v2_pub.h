#pragma once

#include "alg_template_base_pub.h"
#include "reducer_pub.h"
#include "sender_pub.h"

namespace hccl {
class AlignedReduceScatterDoubleRingv2 : public AlgTemplateBase {
   public:
    explicit AlignedReduceScatterDoubleRingv2(HcclDispatcher const dispatcher);
    ~AlignedReduceScatterDoubleRingv2() override;

    virtual HcclResult RunAsync(u32 const rank, u32 const rankSize, std::vector<LINK> const &links) override;

   protected:
    HcclResult Prepare(               //
        DeviceMem &inputMem,          //
        DeviceMem &outputMem,         //
        u64 const count,              //
        HcclDataType const dataType,  //
        Stream const &stream          //
    );
};
}  // namespace hccl
