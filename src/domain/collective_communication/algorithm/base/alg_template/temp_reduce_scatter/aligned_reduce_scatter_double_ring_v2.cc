#include "aligned_reduce_scatter_double_ring_v2.h"
#include <cstddef>
#include "alg_template_register.h"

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
    CHK_PRT_RET(                                                                                         //
        subStreams.size() == 0,                                                                          //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] subStreams.size()[%u] == 0", subStreams.size()),  //
        HCCL_E_PARA                                                                                      //
    );

    CHK_RET(SalGetDataTypeSize(opInfo->dataType, dataTypeSize_));
    opInfo_ = opInfo;
    userRank_ = userRank;
    mainStream_ = stream;
    subStreams_ = subStreams;
    subSignals_ = subSignals;
    mainSignals_ = mainSignals;
    subStream_ = stream;  // TODO: 修改为subStreams_[0]
    reduceAttr_ = reduceAttrBitMap;
    subStreamNum_ = subStreams.size();
    blockMemSize_ = dataTypeSize_ * count;

    HCCL_DEBUG(                                                                                           //
        "[AlignedReduceScatterDoubleRingv2][Prepare]"                                                     //
        "userRank[%u] subStreamNum[%u] dataType[%u] count[%llu] dataTypeSize[%llu] blockMemSize_[%llu] outputMem.size()[%llu]",  //
        userRank_, subStreamNum_, opInfo_->dataType, count, dataTypeSize_, blockMemSize_, outputMem.size()                  //
    );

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

    CHK_RET(ExecEmptyTasks());
    CHK_RET(MainStreamPost());
    CHK_RET(SubStreamWait());
    CHK_RET(RunInitStage(rank, rankSize));
    u32 totalSteps = (rankSize / 2) - 1;
    for (u32 step = 0; step < totalSteps; step++) {
        CHK_RET(RunLoopStage(rank, rankSize, step, totalSteps));
    }
    CHK_RET(SubStreamPost());
    CHK_RET(MainStreamWait());
    CHK_RET(ExecEmptyTasks());

    CHK_RET(LaunchTaskExtend(dispatcher_, stream_, subStreams_));

    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::CheckParameters(  //
    const u32 rank,                                            //
    const u32 rankSize,                                        //
    std::vector<LINK> const &links                             //
) {
    // 检查以下传入的rankId是否一致
    CHK_PRT_RET(                                                                                         //
        rank != userRank_,                                                                               //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] rank[%u] is not userRank[%u]", rank, userRank_),  //
        HCCL_E_PARA                                                                                      //
    );

    // DoubleRingV2版本至少需要4个节点参与通信
    CHK_PRT_RET(                                                                   //
        rankSize < 4,                                                              //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] rankSize is less than 4"),  //
        HCCL_E_PARA                                                                //
    );

    // 检查子流的数量是否小于1, DoubleRingv2算法只需要两个Stream, mainStream和subStream
    CHK_PRT_RET(                                                                       //
        subStreamNum_ < 1,                                                             //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] subStreamNum is less than 1"),  //
        HCCL_E_PARA                                                                    //
    );
    CHK_PRT_RET(                                                                                       //
        mainSignals_.size() != subStreamNum_,                                                          //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] mainSignals.size() is not %u", subStreamNum_),  //
        HCCL_E_PARA                                                                                    //
    );
    CHK_PRT_RET(                                                                                      //
        subSignals_.size() != subStreamNum_,                                                          //
        HCCL_ERROR("[AlignedReduceScatterDoubleRingv2] subSignals.size() is not %u", subStreamNum_),  //
        HCCL_E_PARA                                                                                   //
    );
    for (auto &s : subStreams_) {
        CHK_PTR_NULL(s.ptr());
    }

    HCCL_DEBUG(                                                                               //
        "[AlignedReduceScatterDoubleRingv2][CheckParameters]"                                 //
        "rank[%u] rankSize[%u] links[%u] subStreamNum[%u] mainSignals[%zu] subSignals[%zu]",  //
        rank, rankSize, links.size(), subStreamNum_, mainSignals_.size(), subSignals_.size()  //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::InitializedLinks(  //
    const u32 rank,                                             //
    const u32 rankSize,                                         //
    std::vector<LINK> const &links                              //
) {
    u32 hccsNextRank = (rank + 2) % rankSize;
    u32 hccsPrevRank = (rank + rankSize - 2) % rankSize;
    u32 sioPeerRank = rank % 2 == 0 ? (rank + 1) % rankSize : (rank + rankSize - 1) % rankSize;

    auto initializedLink = [](u32 rankIndex, std::vector<LINK> const &links, LINK &targetlink) {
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
    };

    CHK_RET(initializedLink(hccsNextRank, links, hccsNext_));
    CHK_RET(initializedLink(hccsPrevRank, links, hccsPrev_));
    CHK_RET(initializedLink(sioPeerRank, links, sioPeer_));
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunInitStage(const u32 rank, const u32 rankSize) {
    // 所有Stream同步
    // CHK_RET(MainStreamPost());
    // CHK_RET(SubStreamWait());

    // 计算这一过程所需的全部偏移索引
    u32 sendBlockId = (rank + 2) % rankSize;
    u32 recvBlockId = (rank + 4) % rankSize;

    // 将在LoopStage中需要通过HCCS链路发送出去的数据块从sendBuffer中复制到cclBuffer中
    DeviceMem srcSendBlock, dstSendBlock;
    CHK_RET(GetLocalUserMemBlock(srcSendBlock, sendBlockId));
    CHK_RET(GetLocalTempMemBlock(dstSendBlock, sendBlockId));
    CHK_RET(RunMemcpyAsync(srcSendBlock, dstSendBlock, mainStream_));

    // 将在LoopStage中需要通过HCCS链路接收的数据块从sendBuffer中复制到cclBuffer中
    DeviceMem srcRecvBlock, dstRecvBlock;
    CHK_RET(GetLocalUserMemBlock(srcRecvBlock, recvBlockId));
    CHK_RET(GetLocalTempMemBlock(dstRecvBlock, recvBlockId));
    CHK_RET(RunMemcpyAsync(srcRecvBlock, dstRecvBlock, subStream_));

    // 使用SIO链路对第1步的数据进行Reduce
    DeviceMem srcSendBlock_SIO;
    CHK_RET(GetRemoteUserMemBlock(srcSendBlock_SIO, sioPeer_, sendBlockId));
    CHK_RET(RunReduceAsync(srcSendBlock_SIO, dstSendBlock, mainStream_, sioPeer_));

    // 使用HCCS链路对第2步的数据进行Reduce
    DeviceMem srcRecvBlock_HCCS;
    CHK_RET(GetRemoteUserMemBlock(srcRecvBlock_HCCS, sioPeer_, recvBlockId));  // TODO: 修改为HCCS_Peer链路
    CHK_RET(RunReduceAsync(srcRecvBlock_HCCS, dstRecvBlock, subStream_, sioPeer_));

    // 所有Stream同步, 然后所有Link同步
    // CHK_PRT(SubStreamPost());
    // CHK_PRT(MainStreamWait());
    CHK_PRT(Barrier(mainStream_));

    // 打印运行日志
    HCCL_DEBUG(                                                   //
        "[AlignedReduceScatterDoubleRingv2][RunInitStage]"        //
        "rank[%u] rankSize[%u] sendBlockId[%u] recvBlockId[%u]",  //
        rank, rankSize, sendBlockId, recvBlockId                  //
    );

    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunLoopStage(const u32 rank, const u32 rankSize, u32 step, u32 totalStep) {
    // 获取目的地的地址
    auto getDstMem = [this](DeviceMem &memBlock, bool recvBuffer, u32 blockId, u64 blockSize = 0) {
        if (recvBuffer) {
            blockSize = blockSize > 0 ? blockSize : this->blockMemSize_;
            memBlock = DeviceMem::create(this->opInfo_->outputAddr, blockSize);
        } else {
            CHK_RET(GetLocalTempMemBlock(memBlock, blockId, blockSize));
        }
        return HCCL_SUCCESS;
    };

    // 所有Stream同步
    // CHK_RET(MainStreamPost());
    // CHK_RET(SubStreamWait());

    // 计算这一过程所需的全部偏移索引
    u32 hccsReduceBlockId = (rank + 2 * (step + 2)) % rankSize;
    u32 sioReduceBlockId = (rank + 2 * (step + 3)) % rankSize;

    // 计算这一个Step需要在HCCS链路上进行Reduce的数据块
    DeviceMem dstHccsReduceBlock, srcHccsReduceBlock;
    CHK_RET(getDstMem(dstHccsReduceBlock, step == totalStep - 1, hccsReduceBlockId));
    CHK_RET(GetRemoteTempMemBlock(srcHccsReduceBlock, hccsNext_, hccsReduceBlockId));
    CHK_RET(RunReduceAsync(srcHccsReduceBlock, dstHccsReduceBlock, mainStream_, hccsNext_));

    // 最后一步不需要SIO链路的数据Reduce
    if (step != totalStep - 1) {
        // 计算这一个Step需要在HCCS链路上进行Reduce的数据块, 先做一次MemCpy
        DeviceMem dstSioReduceBlock, srcSioReduceBlock;
        CHK_RET(getDstMem(dstSioReduceBlock, step == totalStep - 2, sioReduceBlockId));
        CHK_RET(GetLocalUserMemBlock(srcSioReduceBlock, sioReduceBlockId));
        CHK_RET(RunMemcpyAsync(srcSioReduceBlock, dstSioReduceBlock, subStream_));

        // 计算这一个Step需要在SIO链路上进行Reduce的数据块, 继续做Reduce操作
        DeviceMem srcSioReduceBlock_SIO;
        CHK_RET(GetRemoteUserMemBlock(srcSioReduceBlock_SIO, sioPeer_, sioReduceBlockId));
        CHK_RET(RunReduceAsync(srcSioReduceBlock_SIO, dstSioReduceBlock, subStream_, sioPeer_));
    }

    // 所有Stream同步, 然后所有Link同步
    // CHK_PRT(SubStreamPost());
    // CHK_PRT(MainStreamWait());
    CHK_PRT(Barrier(mainStream_));

    // 打印运行日志
    HCCL_DEBUG(                                                                                     //
        "[AlignedReduceScatterDoubleRingv2][RunLoopStage]"                                          //
        "rank[%u] rankSize[%u] hccsReduceBlockId[%u] sioReduceBlockId[%u] step[%u] totalStep[%u]",  //
        rank, rankSize, hccsReduceBlockId, sioReduceBlockId, step, totalStep                        //
    );

    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::GetMemBlock(  //
    DeviceMem &memBlock,                                   //
    bool cclBuffer,                                        //
    u32 blockId,                                           //
    u64 blockSize,                                         //
    LINK link                                              //
) {
    void *ptr;
    u64 totalSize, globalOffset = 0;
    u64 offset = blockId * blockSize;
    blockSize = blockSize > 0 ? blockSize : blockMemSize_;
    if (link == nullptr) {
        ptr = cclBuffer ? inputMem_.ptr() : opInfo_->inputAddr;
        totalSize = cclBuffer ? inputMem_.size() : opInfo_->count * dataTypeSize_;
    } else {
        if (cclBuffer) {
            link->GetRemoteMem(UserMemType::OUTPUT_MEM, &ptr);
            link->GetRemoteMemSize(UserMemType::OUTPUT_MEM, totalSize);
            CHK_PTR_NULL(ptr);
        } else {
            link->GetRemoteMem(UserMemType::INPUT_MEM, &ptr);
            link->GetRemoteMemSize(UserMemType::INPUT_MEM, totalSize);
            CHK_PTR_NULL(ptr);
            ptr = reinterpret_cast<s8 *>(ptr) + baseOffset_;
            globalOffset = baseOffset_;
        }
    }
    CHK_PRT_RET(                                                          //
        offset + blockSize + globalOffset > totalSize,                    //
        HCCL_ERROR(                                                       //
            "[AlignedReduceScatterDoubleRingv2][GetMemBlock]"             //
            "cclBuffer[%u] blockId[%u] blockSize[%llu] totalSize[%llu]",  //
            cclBuffer, blockId, blockSize, totalSize                      //
            ),                                                            //
        HCCL_E_PARA                                                       //
    );
    ptr = reinterpret_cast<s8 *>(ptr) + offset;
    memBlock = DeviceMem::create(ptr, blockSize);
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::GetRemoteUserMemBlock(  //
    DeviceMem &memBlock,                                             //
    LINK link,                                                       //
    u32 blockId,                                                     //
    u64 blockSize                                                    //
) {
    return GetMemBlock(memBlock, false, blockId, blockSize, link);
}

HcclResult AlignedReduceScatterDoubleRingv2::GetRemoteTempMemBlock(  //
    DeviceMem &memBlock,                                             //
    LINK link,                                                       //
    u32 blockId,                                                     //
    u64 blockSize                                                    //
) {
    return GetMemBlock(memBlock, true, blockId, blockSize, link);
}

HcclResult AlignedReduceScatterDoubleRingv2::GetLocalUserMemBlock(DeviceMem &memBlock, u32 blockId, u64 blockSize) {
    return GetMemBlock(memBlock, false, blockId, blockSize, nullptr);
}

HcclResult AlignedReduceScatterDoubleRingv2::GetLocalTempMemBlock(DeviceMem &memBlock, u32 blockId, u64 blockSize) {
    return GetMemBlock(memBlock, true, blockId, blockSize, nullptr);
}

HcclResult AlignedReduceScatterDoubleRingv2::RunReduceAsync(  //
    DeviceMem const &src,                                     //
    DeviceMem &dst,                                           //
    Stream &stream,                                           //
    const LINK &link                                          //
) {
    CHK_PRT_RET(                                                                                            //
        src.size() != dst.size() || src.size() != opInfo_->count * dataTypeSize_,                           //
        HCCL_ERROR(                                                                                         //
            "[AlignedReduceScatterDoubleRingv2][RunReduceAsync]"                                            //
            "srcMem.size()[%llu], dstMem.size()[%llu], opInfo_->count * dataTypeSize_[%llu] Check failed",  //
            src.size(), dst.size(), opInfo_->count * dataTypeSize_                                          //
            ),                                                                                              //
        HCCL_E_PARA                                                                                         //
    );
    CHK_RET(HcclReduceAsync(    //
        dispatcher_,            // HcclDispatcher dispatcherPtr
        src.ptr(),              // void *src
        opInfo_->count,         // uint64_t count
        opInfo_->dataType,      // HcclDataType datatype
        opInfo_->reduceOp,      // HcclReduceOp reduceOp
        stream,                 // Stream &stream
        dst.ptr(),              // void *dst
        link->GetRemoteRank(),  // u32 remoteUserRank
        link->GetLinkType(),    // LinkType linkType
        INLINE_REDUCE_BIT       // u64 reduceAttr
        ));
    HCCL_DEBUG(                                                                                            //
        "[AlignedReduceScatterDoubleRingv2][RunReduceAsync]"                                               //
        "src[%p] dst[%p] reduceOp[%u] stream[%p] remoteRank[%u] linkType[%u]",                             //
        src.ptr(), dst.ptr(), opInfo_->reduceOp, stream.ptr(), link->GetRemoteRank(), link->GetLinkType()  //
    );
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::RunMemcpyAsync(  //
    DeviceMem const &src,                                     //
    DeviceMem &dst,                                           //
    Stream &stream                                            //
) {
    CHK_PRT_RET(                                                  //
        src.size() != dst.size(),                                 //
        HCCL_ERROR(                                               //
            "[AlignedReduceScatterDoubleRingv2][RunReduceAsync]"  //
            "srcMem.size()[%u] != dstMem.size()[%u]",             //
            src.size(), dst.size()                                //
            ),                                                    //
        HCCL_E_PARA                                               //
    );
    CHK_RET(HcclD2DMemcpyAsync(  //
        dispatcher_,             // HcclDispatcher dispatcherPtr
        dst,                     // DeviceMem &dst
        src,                     // const DeviceMem &src
        stream                   // Stream &stream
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
    for (u32 signalIndex = 0; signalIndex < subStreamNum_; signalIndex++) {
        CHK_RET(AlgTemplateBase::ExecEmptyTask(inputMem_, outputMem_, subStreams_[signalIndex], dispatcher_));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::MainStreamPost() {
    for (u32 signalIndex = 0; signalIndex < subStreamNum_; signalIndex++) {
        CHK_RET(LocalNotify::Post(stream_, dispatcher_, subSignals_[signalIndex], profilerInput_.stage));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::SubStreamWait() {
    for (u32 streamIndex = 0; streamIndex < subStreamNum_; streamIndex++) {
        CHK_RET(LocalNotify::Wait(     //
            subStreams_[streamIndex],  //
            dispatcher_,               //
            subSignals_[streamIndex],  //
            profilerInput_.stage       //
            ));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::MainStreamWait() {
    for (u32 signalIndex = 0; signalIndex < subStreamNum_; signalIndex++) {
        CHK_RET(LocalNotify::Wait(stream_, dispatcher_, mainSignals_[signalIndex], profilerInput_.stage));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::SubStreamPost() {
    for (u32 streamIndex = 0; streamIndex < subStreamNum_; streamIndex++) {
        CHK_RET(LocalNotify::Post(      //
            subStreams_[streamIndex],   //
            dispatcher_,                //
            mainSignals_[streamIndex],  //
            profilerInput_.stage        //
            ));
    }
    return HCCL_SUCCESS;
}

HcclResult AlignedReduceScatterDoubleRingv2::Barrier(Stream &stream) {
    // 1. 在环上的设备进行环形通知
    CHK_PRT(hccsNext_->TxAck(stream));
    CHK_PRT(hccsPrev_->RxAck(stream));

    // 2. 配对的设备进行点对点通知
    CHK_PRT(sioPeer_->TxAck(stream));
    CHK_PRT(sioPeer_->RxAck(stream));

    // 3. 环上的设备发送Ready信号
    CHK_PRT(hccsPrev_->TxDataSignal(stream));
    CHK_PRT(hccsNext_->RxDataSignal(stream));

    // 4. 配对的设备发送Ready信号
    CHK_PRT(sioPeer_->TxDataSignal(stream));
    CHK_PRT(sioPeer_->RxDataSignal(stream));

    return HCCL_SUCCESS;
}

REGISTER_TEMPLATE(TemplateType::TEMPLATE_REDUCESCATTER_DB_RING_V2, AlignedReduceScatterDoubleRingv2);

}  // namespace hccl
