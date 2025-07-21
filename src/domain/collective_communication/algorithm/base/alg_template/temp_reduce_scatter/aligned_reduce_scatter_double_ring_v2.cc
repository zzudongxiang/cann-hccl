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
    activeSubstreamNum_ = subStreams_.size();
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
    LINK sioPeer = links[DOUBLE_RING_V2_SIO_PEER_RANK];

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
    //     dispatcher_,                // HcclDispatcher dispatcherPtr
    //     remoteMem,                  // hccl::DeviceMem &dst
    //     inputMem_,                  // const hccl::DeviceMem &src
    //     stream_,                    // hccl::Stream &stream
    //     hccsNext->GetRemoteRank(),  // u32 remoteUserRank
    //     hccsNext->GetLinkType()     // hccl::LinkType inLinkType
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
    if (links.size() < DOUBLE_RING_V2_MIN_LINK_NUMS) {
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] links size is less than DOUBLE_RING_V2_MIN_LINK_NUMS");
        return HCCL_E_PARA;
    }
    for (auto &link : links) {                                      //
        HCCL_DEBUG(                                                 //
            "[AlignedReduceScatterDoubleRingv2]"                    //
            "link[%p] remoteRank[%u] linkType[%u]",                 //
            link.get(), link->GetRemoteRank(), link->GetLinkType()  //
        );
    }

    // 检查子流不能为空
    for (auto &s : subStreams_) {
        CHK_PTR_NULL(s.ptr());
    }

    // 检查子流的数量是否大于2, 一个主流用于奇数环与偶数环之间的同步，两个从流用于双环的收发
    // TODO: 检查是否需要将流的申请需求改为2, 现在的结果是3
    CHK_PRT_RET(                                                                             //
        activeSubstreamNum_ <= 2,                                                            //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] activeSubstreamNum is less than 2"),  //
        HCCL_E_PARA                                                                          //
    );
    CHK_PRT_RET(                                                                                             //
        mainSignals_.size() != activeSubstreamNum_,                                                          //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] mainSignals.size() is not %u", activeSubstreamNum_),  //
        HCCL_E_PARA                                                                                          //
    );
    CHK_PRT_RET(                                                                                            //
        subSignals_.size() != activeSubstreamNum_,                                                          //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] subSignals.size() is not %u", activeSubstreamNum_),  //
        HCCL_E_PARA                                                                                         //
    );
    for (auto &s : subStreams_) {
        CHK_PTR_NULL(s.ptr());
    }
    HCCL_DEBUG(                                                                                        //
        "[AlignedReduceScatterDoubleRingv2] activeSubstreamNum[%u] mainSignals[%zu] subSignals[%zu]",  //
        activeSubstreamNum_, mainSignals_.size(), subSignals_.size()                                   //
    );

    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::ExecEmptyTasks() {
    for (u32 signalIndex = 0; signalIndex < activeSubstreamNum_; signalIndex++) {
        CHK_RET(AlgTemplateBase::ExecEmptyTask(inputMem_, outputMem_, subStreams_[signalIndex], dispatcher_));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::MainRecordSub() {
    for (u32 signalIndex = 0; signalIndex < activeSubstreamNum_; signalIndex++) {
        CHK_RET(LocalNotify::Post(stream_, dispatcher_, subSignals_[signalIndex], profilerInput_.stage));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::SubWaitMain() {
    for (u32 streamIndex = 0; streamIndex < activeSubstreamNum_; streamIndex++) {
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
    for (u32 signalIndex = 0; signalIndex < activeSubstreamNum_; signalIndex++) {
        CHK_RET(LocalNotify::Wait(stream_, dispatcher_, mainSignals_[signalIndex], profilerInput_.stage));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::SubRecordMain() {
    for (u32 streamIndex = 0; streamIndex < activeSubstreamNum_; streamIndex++) {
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
