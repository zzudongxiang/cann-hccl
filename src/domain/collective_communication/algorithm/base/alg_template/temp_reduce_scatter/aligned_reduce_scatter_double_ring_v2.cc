#include "aligned_reduce_scatter_double_ring_v2.h"
#include "alg_template_register.h"
#include "calc_double_ring_v2_transport_req_pub.h"

namespace hccl {
AlignedReduceScatterDoubleRingv2::AlignedReduceScatterDoubleRingv2(HcclDispatcher const dispatcher)
    : AlgTemplateBase(dispatcher) {}

AlignedReduceScatterDoubleRingv2::~AlignedReduceScatterDoubleRingv2() {}

HcclResult AlignedReduceScatterDoubleRingv2::Prepare(                      //
    DeviceMem &inputMem,                                                   //
    DeviceMem &outputMem,                                                  //
    DeviceMem &scratchMem,                                                 //
    const u64 count,                                                       //
    const HcclDataType dataType,                                           //
    Stream const &stream,                                                  //
    std::vector<std::vector<Slice>> const &multRingsSlices,                //
    const HcclReduceOp reductionOp,                                        //
    const u32 root,                                                        //
    const u64 baseOffset,                                                  //
    bool const disableDMAReduce,                                           //
    const u64 reduceAttrBitMap,                                            //
    HcomCollOpInfo const *opInfo,                                          //
    const u32 userRank,                                                    //
    std::vector<Stream> &subStreams,                                       //
    std::vector<std::shared_ptr<LocalNotify>> const &mainSignals,          //
    std::vector<std::shared_ptr<LocalNotify>> const &subSignals,           //
    std::vector<std::vector<u32>> const &ringsOrders,                      //
    std::vector<std::vector<Slice>> const &userMemInputSlicesOfDoubleRing  //
) {
    opInfo_ = opInfo;
    userRank_ = userRank;
    subStreams_ = subStreams;
    subSignals_ = subSignals;
    mainSignals_ = mainSignals;
    reduceAttr_ = reduceAttrBitMap;
    return AlgTemplateBase::Prepare(  //
        inputMem,                     //
        outputMem,                    //
        scratchMem,                   //
        count,                        //
        dataType,                     //
        stream,                       //
        multRingsSlices,              //
        reductionOp,                  //
        root,                         //
        baseOffset,                   //
        disableDMAReduce              //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunAsync(  //
    u32 const rank,                                     //
    u32 const rankSize,                                 //
    std::vector<LINK> const &links                      //
) {
    // 基本的检查
    HcclResult ret = HCCL_SUCCESS;
    CHK_RET(CheckParameters(rank, rankSize, links));

    CHK_RET(MainRecordSub());  // 主流通知从流开始
    CHK_RET(SubWaitMain());    // 从流等待主流通知

    // TODO: TEST
    LINK hccsNext = links[DOUBLE_RING_V2_HCCS_NEXT_RANK];
    LINK hccsPrev = links[DOUBLE_RING_V2_HCCS_PREV_RANK];
    LINK hccsPeer = links[DOUBLE_RING_V2_HCCS_PEER_RANK];
    LINK sioPeer = links[DOUBLE_RING_V2_SIO_PEER_RANK];

    CHK_RET(hccsNext->TxAck(stream_));
    CHK_RET(hccsPrev->RxAck(subStreams_[0]));

    HCCL_DEBUG(                                                                        //
        "[zzudongxiang]dispatcher_[%p], inputMem_[%p], outputMem_[%p], stream_[%p], "  //
        "hccsNext->GetRemoteRank()[%u], hccsNext->GetLinkType()[%u]",                  //
        dispatcher_, inputMem_.ptr(), outputMem_.ptr(), stream_.ptr(),                 //
        hccsNext->GetRemoteRank(), hccsNext->GetLinkType()                             //
    );
    CHK_RET(AlgTemplateBase::ExecEmptyTask(inputMem_, outputMem_, stream_, dispatcher_));
    CHK_RET(ExecEmptyTasks());
    void *remoteMemPtr = nullptr;
    u64 remoteMemSize = 0;
    HcclResult getMemRet = hccsNext->GetRemoteMem(UserMemType::INPUT_MEM, &remoteMemPtr);
    if (getMemRet != HCCL_SUCCESS) {
        HCCL_ERROR("Failed to get remote memory pointer from hccsNext");
        return getMemRet;
    }
    getMemRet = hccsNext->GetRemoteMemSize(UserMemType::INPUT_MEM, remoteMemSize);
    if (getMemRet != HCCL_SUCCESS) {
        HCCL_ERROR("Failed to get remote memory pointer from hccsNext");
        return getMemRet;
    }
    HCCL_DEBUG("[zzudongxiang]remoteMemPtr[%p] size[%zu] inputMemSize[%zu] remoteRank[%u] linkType[%u]",          //
               remoteMemPtr, remoteMemSize, inputMem_.size(), hccsNext->GetRemoteRank(), hccsNext->GetLinkType()  //
    );
    DeviceMem remoteMem(static_cast<s8 *>(remoteMemPtr), remoteMemSize);
    // TODO: DataCopy Demo
    // CHK_RET(HcclD2DMemcpyAsync(     //
    //     dispatcher_,                //
    //     remoteMem,                  //
    //     inputMem_,                  //
    //     stream_,                    //
    //     hccsNext->GetRemoteRank(),  //
    //     hccsNext->GetLinkType()     //
    //     ));

    // TODO: ReduceOp Demo
    CHK_RET(HcclReduceAsync(        //
        dispatcher_,                // HcclDispatcher dispatcherPtr
        remoteMem.ptr(),            // void *src
        opInfo_->count,             // uint64_t count
        opInfo_->dataType,          // HcclDataType datatype
        opInfo_->reduceOp,          // HcclReduceOp reduceOp
        stream_,                    // hccl::Stream &stream
        inputMem_.ptr(),            // void *dst
        hccsNext->GetRemoteRank(),  // u32 remoteUserRank
        hccsNext->GetLinkType(),    // hccl::LinkType linkType
        INLINE_REDUCE_BIT           // u64 reduceAttr
        ));
    CHK_RET(AlgTemplateBase::ExecEmptyTask(inputMem_, outputMem_, stream_, dispatcher_));
    CHK_RET(ExecEmptyTasks());

    CHK_RET(hccsPrev->TxDataSignal(subStreams_[0]));
    CHK_RET(hccsNext->RxDataSignal(stream_));

    CHK_RET(SubRecordMain());  // 从流通知主流完成
    CHK_RET(MainWaitSub());    // 主流等待从流通知

    // TODO: 实现算法的逻辑编排
    HCCL_INFO("[AlignedReduceScatterDoubleRingv2][RunAsync]zzudongxiang");
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::CheckParameters(  //
    const u32 rank,                                            //
    const u32 rankSize,                                        //
    std::vector<LINK> const &links                             //
) {
    // 检查链路资源是否准备就绪
    if (links.size() < DOUBLE_RING_V2_MIN_RANK_SIZE) {
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] links size is less than DOUBLE_RING_V2_MIN_RANK_SIZE");
        return HCCL_E_PARA;
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::GetActiveSubstreamNum(u32 &activeSubstreamNum) {
    activeSubstreamNum = subStreams_.size();
    if (GetWorkflowMode() != HcclWorkflowMode::HCCL_WORKFLOW_MODE_OPS_KERNEL_INFO_LIB && disableDMAReduce_) {
        if (subStreams_.size() <= 2) {
            HCCL_ERROR(                                                                                   //
                "[AlignedReduceScatterDoubleRingv2][GetActiveSubstreamNum]subStreams_.size()[%zu] <= 2",  //
                subStreams_.size()                                                                        //
            );
            return HCCL_E_PARA;
        }
        activeSubstreamNum = subStreams_.size() - 2;
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::ExecEmptyTasks() {
    u32 activeSubstreamNum = 0;
    CHK_RET(GetActiveSubstreamNum(activeSubstreamNum));
    for (u32 signalIndex = 0; signalIndex < activeSubstreamNum; signalIndex++) {
        CHK_RET(AlgTemplateBase::ExecEmptyTask(inputMem_, outputMem_, subStreams_[signalIndex], dispatcher_));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::MainRecordSub() {
    u32 activeSubstreamNum = 0;
    CHK_RET(GetActiveSubstreamNum(activeSubstreamNum));
    for (u32 signalIndex = 0; signalIndex < activeSubstreamNum; signalIndex++) {
        CHK_RET(LocalNotify::Post(stream_, dispatcher_, subSignals_[signalIndex], profilerInput_.stage));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::SubWaitMain() {
    u32 activeSubstreamNum = 0;
    CHK_RET(GetActiveSubstreamNum(activeSubstreamNum));
    for (u32 streamIndex = 0; streamIndex < activeSubstreamNum; streamIndex++) {
        CHK_RET(LocalNotify::Wait(     //
            subStreams_[streamIndex],  //
            dispatcher_,               //
            subSignals_[streamIndex],  //
            profilerInput_.stage       //
            ));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::MainWaitSub() {
    u32 activeSubstreamNum = 0;
    CHK_RET(GetActiveSubstreamNum(activeSubstreamNum));
    for (u32 signalIndex = 0; signalIndex < activeSubstreamNum; signalIndex++) {
        CHK_RET(LocalNotify::Wait(stream_, dispatcher_, mainSignals_[signalIndex], profilerInput_.stage));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::SubRecordMain() {
    u32 activeSubstreamNum = 0;
    CHK_RET(GetActiveSubstreamNum(activeSubstreamNum));
    for (u32 streamIndex = 0; streamIndex < activeSubstreamNum; streamIndex++) {
        CHK_RET(LocalNotify::Post(      //
            subStreams_[streamIndex],   //
            dispatcher_,                //
            mainSignals_[streamIndex],  //
            profilerInput_.stage        //
            ));
    }
    return HCCL_SUCCESS;
}

REGISTER_TEMPLATE(TemplateType::TEMPLATE_REDUCESCATTER_DB_RING_V2, AlignedReduceScatterDoubleRingv2);

}  // namespace hccl
