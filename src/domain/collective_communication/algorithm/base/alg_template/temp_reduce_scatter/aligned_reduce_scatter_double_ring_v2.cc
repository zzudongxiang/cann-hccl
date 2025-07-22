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
    subStreams_ = subStreams;
    subSignals_ = subSignals;
    mainSignals_ = mainSignals;
    reduceAttr_ = reduceAttrBitMap;
    blockMemSize_ = outputMem.size();
    activeSubstreamNum_ = subStreams.size();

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
}

HcclResult AlignedReduceScatterDoubleRingv2::RunAsync(  //
    u32 const rank,                                     //
    u32 const rankSize,                                 //
    std::vector<LINK> const &links                      //
) {
    HCCL_INFO(                                          //
        "[AlignedReduceScatterDoubleRingv2][RunAsync]"  //
        "rank[%u] rankSize[%u] links.size()[%u]",       //
        rank, rankSize, links.size()                    //
    );
    CHK_RET(CheckParameters(rank, rankSize, links));
    CHK_RET(InitializedLinks(rank, rankSize, links));

    CHK_RET(MainRecordSub());
    CHK_RET(SubWaitMain());
    CHK_RET(ExecEmptyTasks());
    CHK_RET(RunInitStage(rank, rankSize));
    u32 totalSteps = (rankSize / 2) - 1;
    for (u32 step = 0; step < totalSteps; step++) {
        CHK_RET(RunLoopStage(rank, rankSize, step, step == totalSteps - 1));
    }
    CHK_RET(RunFinalStage(rank, rankSize));
    CHK_RET(SubRecordMain());
    CHK_RET(MainWaitSub());
    CHK_RET(ExecEmptyTasks());

    CHK_RET(LaunchTaskExtend(dispatcher_, stream_, subStreams_));

    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::CheckParameters(  //
    const u32 rank,                                            //
    const u32 rankSize,                                        //
    std::vector<LINK> const &links                             //
) {
    // DoubleRingV2版本至少需要4个节点参与通信
    CHK_PRT_RET(                                                                   //
        rankSize < 4,                                                              //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] rankSize is less than 4"),  //
        HCCL_E_PARA                                                                //
    );

    // 检查子流的数量是否大于2, 一个主流用于奇数环与偶数环之间的同步，两个从流用于双环的收发
    // TODO: 检查是否需要将流的申请需求改为2, 现在的结果是3
    CHK_PRT_RET(                                                                             //
        activeSubstreamNum_ < 2,                                                             //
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

    HCCL_DEBUG(                                                                                     //
        "[AlignedReduceScatterDoubleRingv2][CheckParameters]"                                       //
        "rank[%u] rankSize[%u] links[%u] activeSubstreamNum[%u] mainSignals[%zu] subSignals[%zu]",  //
        rank, rankSize, links.size(), activeSubstreamNum_, mainSignals_.size(), subSignals_.size()  //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::InitializedLink(  //
    u32 rankIndex,                                             //
    std::vector<LINK> const &links,                            //
    LINK &targetlink                                           //
) {
    CHK_PRT_RET(                                                   //
        rankIndex > links.size() - 1,                              //
        HCCL_ERROR(                                                //
            "[AlignedReduceScatterDoubleRingv2][InitializedLink]"  //
            "index[%u] out of links.size()[%u]",
            rankIndex, links.size()  //
            ),                       //
        HCCL_E_PARA                  //
    );
    targetlink = links[rankIndex];
    CHK_SMART_PTR_NULL(targetlink);
    HCCL_DEBUG(                                                                   //
        "[AlignedReduceScatterDoubleRingv2]"                                      //
        "link[%p] remoteRank[%u] linkType[%u]",                                   //
        targetlink.get(), targetlink->GetRemoteRank(), targetlink->GetLinkType()  //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::InitializedLinks(  //
    const u32 rank,                                             //
    const u32 rankSize,                                         //
    std::vector<LINK> const &links                              //
) {
    u32 hccsNextRank = (rank + 2) % rankSize;
    u32 hccsPrevRank = (rank + rankSize - 2 ) % rankSize;
    u32 sioPeerRank = rank % 2 == 0 ? (rank + 1) % rankSize : (rank + rankSize - 1) % rankSize;
    CHK_RET(InitializedLink(hccsNextRank, links, hccsNext_));
    CHK_RET(InitializedLink(hccsPrevRank, links, hccsPrev_));
    CHK_RET(InitializedLink(sioPeerRank, links, sioPeer_));
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunInitStage(const u32 rank, const u32 rankSize) {
    CHK_RET(hccsNext_->TxAck(stream_));
    CHK_RET(hccsPrev_->RxAck(stream_));

    // 1. 准备HCCS链路上下一个数据块需要的数据
    void *hccsSrcPtr;
    void *hccsDstPtr;
    u32 hccsBlockOffset = (rank + 2) % rankSize;
    u64 hccsOffset = hccsBlockOffset * blockMemSize_;
    CHK_RET(sioPeer_->GetRemoteMem(UserMemType::INPUT_MEM, &hccsSrcPtr));
    hccsSrcPtr = reinterpret_cast<s8 *>(hccsSrcPtr) + hccsOffset;
    hccsDstPtr = reinterpret_cast<s8 *>(opInfo_->inputAddr) + hccsOffset;
    CHK_RET(RunReduceAsync(hccsSrcPtr, hccsDstPtr, stream_, sioPeer_));

    // 2. 准备SIO链路上下一个数据块需要的数据
    // TODO: 这里可以考虑使用HCCS链路进行传输实现负载均衡, 但是目前版本不支持该特性
    void *sioSrcPtr;
    void *sioDstPtr;
    u32 sioBlockOffset = (rank + 4) % rankSize;
    u64 sioOffset = sioBlockOffset * blockMemSize_;
    CHK_RET(sioPeer_->GetRemoteMem(UserMemType::INPUT_MEM, &sioSrcPtr));
    sioSrcPtr = reinterpret_cast<s8 *>(sioSrcPtr) + sioOffset;
    sioDstPtr = reinterpret_cast<s8 *>(opInfo_->inputAddr) + sioOffset;
    CHK_RET(RunReduceAsync(sioSrcPtr, sioDstPtr, stream_, sioPeer_));

    CHK_PRT(hccsPrev_->TxDataSignal(stream_));
    CHK_RET(hccsNext_->RxDataSignal(stream_));

    HCCL_DEBUG(                                                          //
        "[AlignedReduceScatterDoubleRingv2][RunInitStage]"               //
        "rank[%u] rankSize[%u] hccsBlockOffset[%u] sioBlockOffset[%u]",  //
        rank, rankSize, hccsBlockOffset, sioBlockOffset                  //
    );

    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunLoopStage(const u32 rank, const u32 rankSize, u32 step, bool lastStep) {
    CHK_RET(hccsNext_->TxAck(stream_));
    CHK_RET(hccsPrev_->RxAck(stream_));

    // 1. 处理HCCS链路的数据块
    void *hccsSrcPtr;
    void *hccsDstPtr;
    u32 hccsBlockOffset = (rank + 2 * (step + 2)) % rankSize;
    u64 hccsOffset = hccsBlockOffset * blockMemSize_;
    CHK_RET(hccsNext_->GetRemoteMem(UserMemType::INPUT_MEM, &hccsSrcPtr));
    hccsSrcPtr = reinterpret_cast<s8 *>(hccsSrcPtr) + hccsOffset;
    hccsDstPtr = reinterpret_cast<s8 *>(opInfo_->inputAddr) + hccsOffset;
    CHK_RET(PrtDeviceMemFP32(rank, hccsSrcPtr));
    CHK_RET(RunReduceAsync(hccsSrcPtr, hccsDstPtr, stream_, hccsNext_));

    // 2. 处理SIO链路的数据块
    u32 sioBlockOffset = (rank + 2 * (step + 3)) % rankSize;
    u64 sioOffset = sioBlockOffset * blockMemSize_;
    if (!lastStep) {
        void *sioSrcPtr;
        void *sioDstPtr;
        CHK_RET(sioPeer_->GetRemoteMem(UserMemType::INPUT_MEM, &sioSrcPtr));
        sioSrcPtr = reinterpret_cast<s8 *>(sioSrcPtr) + sioOffset;
        sioDstPtr = reinterpret_cast<s8 *>(opInfo_->inputAddr) + sioOffset;
        CHK_RET(PrtDeviceMemFP32(rank, sioSrcPtr));
        CHK_RET(RunReduceAsync(sioSrcPtr, sioDstPtr, stream_, sioPeer_));
    }
    CHK_PRT(hccsPrev_->TxDataSignal(stream_));
    CHK_RET(hccsNext_->RxDataSignal(stream_));

    HCCL_DEBUG(                                                                   //
        "[AlignedReduceScatterDoubleRingv2][RunLoopStage]"                        //
        "rank[%u] rankSize[%u] step[%u] hccsBlockOffset[%u] sioBlockOffset[%u]",  //
        rank, rankSize, step, hccsBlockOffset, sioBlockOffset                     //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunFinalStage(const u32 rank, const u32 rankSize) {
    CHK_RET(hccsNext_->TxAck(stream_));
    CHK_RET(hccsPrev_->RxAck(stream_));

    // 将sendBuffer中对应区块的数据复制到recvBuffer中
    u64 offset = rank * blockMemSize_;
    auto inputMem = DeviceMem::create(reinterpret_cast<s8 *>(opInfo_->inputAddr) + offset, blockMemSize_);
    auto outputMem = DeviceMem::create(opInfo_->outputAddr, blockMemSize_);
    CHK_RET(RunMemcpyAsync(outputMem, inputMem, stream_));

    CHK_PRT(hccsPrev_->TxDataSignal(stream_));
    CHK_RET(hccsNext_->RxDataSignal(stream_));

    HCCL_DEBUG("[AlignedReduceScatterDoubleRingv2][RunFinalStage]rank[%u] rankSize[%u]", rank, rankSize);
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::PrtDeviceMemFP32(u32 rank, void *ptr) {
    return HCCL_SUCCESS;
    u32 count = 1;
    u32 dataTypeSize = sizeof(float);
    void *hostMem = malloc(dataTypeSize * count);
    CHK_PRT(StreamSync(dispatcher_, stream_));
    CHK_RET(HcclMemcpyAsync(                                   //
        dispatcher_,                                           //
        hostMem,                                               //
        dataTypeSize * count,                                  //
        ptr,                                                   //
        dataTypeSize * count,                                  //
        HcclRtMemcpyKind::HCCL_RT_MEMCPY_KIND_DEVICE_TO_HOST,  //
        stream_,                                               //
        rank,                                                  //
        LinkType::LINK_ONCHIP                                  //
        ));
    float *inputMemPtr = reinterpret_cast<float *>(hostMem);
    for (u32 i = 0; i < count; i++) {
        HCCL_DEBUG("[AlignedReduceScatterDoubleRingv2][PrtDeviceMem]DeviceMem[%p] [%u] = %f", ptr, i, inputMemPtr[i]);
    }
    free(hostMem);
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunReduceAsync(  //
    void *src,                                                //
    void *dst,                                                //
    hccl::Stream &stream,                                     //
    LINK &link                                                //
) {
    CHK_RET(HcclReduceAsync(    //
        dispatcher_,            // HcclDispatcher dispatcherPtr
        src,                    // void *src
        opInfo_->count,         // uint64_t count
        opInfo_->dataType,      // HcclDataType datatype
        opInfo_->reduceOp,      // HcclReduceOp reduceOp
        stream,                 // hccl::Stream &stream
        dst,                    // void *dst
        link->GetRemoteRank(),  // u32 remoteUserRank
        link->GetLinkType(),    // hccl::LinkType linkType
        INLINE_REDUCE_BIT       // u64 reduceAttr
        ));
    HCCL_DEBUG(                                                                                //
        "[AlignedReduceScatterDoubleRingv2][RunReduceAsync]"                                   //
        "src[%p] dst[%p] reduceOp[%u] stream[%p] remoteRank[%u] linkType[%u]",                 //
        src, dst, opInfo_->reduceOp, stream.ptr(), link->GetRemoteRank(), link->GetLinkType()  //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunMemcpyAsync(  //
    hccl::DeviceMem &dst,                                     //
    hccl::DeviceMem const &src,                               //
    hccl::Stream &stream                                      //
) {
    CHK_RET(HcclD2DMemcpyAsync(  //
        dispatcher_,             // HcclDispatcher dispatcherPtr
        dst,                     // hccl::DeviceMem &dst
        src,                     // const hccl::DeviceMem &src
        stream                   // hccl::Stream &stream
        ));
    HCCL_DEBUG(                                                                  //
        "[AlignedReduceScatterDoubleRingv2][RunMemcpyAsync]"                     //
        "src.ptr()[%p] src.size()[%u] dst.ptr()[%p] dst.size()[%u] stream[%p]",  //
        src.ptr(), src.size(), dst.ptr(), dst.size(), stream.ptr()               //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::ExecEmptyTasks() {
    CHK_RET(AlgTemplateBase::ExecEmptyTask(inputMem_, outputMem_, stream_, dispatcher_));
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
