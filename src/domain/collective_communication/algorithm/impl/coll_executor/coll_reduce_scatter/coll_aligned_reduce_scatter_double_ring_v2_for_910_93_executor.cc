#include "coll_aligned_reduce_scatter_double_ring_v2_for_910_93_executor.h"
#include "alg_template_register.h"

namespace hccl {
CollAlignedReduceScatterDoubleRingv2For91093Executor::CollAlignedReduceScatterDoubleRingv2For91093Executor(  //
    HcclDispatcher const dispatcher,                                                                         //
    std::unique_ptr<TopoMatcher>& topoMatcher                                                                //
    )
    : CollReduceScatterRingFor91093Executor(dispatcher, topoMatcher) {
    DMAReduceFlag_ = (workflowMode_ == HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE);
    HCCL_DEBUG(                                                         //
        "[CollAlignedReduceScatterDoubleRingv2For91093Executor][init]"  //
        "DMAReduceFlag[%u]",                                            //
        DMAReduceFlag_                                                  //
    );
}
HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::KernelRun(OpParam const& param, ExecMem& execMem) {
    HcclResult ret = HCCL_SUCCESS;
    CHK_RET(CheckCommSize(COMM_LEVEL0, COMM_INDEX_0));
    SubCommInfo level0RingCommInfo = GetSubCommInfo(COMM_LEVEL0, COMM_INDEX_0);
    // 检查链路资源是否准备就绪
    for (auto& opCommTransport : algResResp_->opTransportResponse) {
        u32 planeId = 0;
        for (auto& transport : opCommTransport) {
            for (u32 i = 0; i < transport.links.size(); i++) {
                if (transport.status[i] == TransportStatus::READY) {
                    HCCL_INFO(                                                                              //
                        "[zzudongxiang]userRank[%u], linkType[%d], planeId[%d], linkIndex[%d]",             //
                        transport.links[i]->GetRemoteRank(), transport.links[i]->GetLinkType(), planeId, i  //
                    );
                }
            }
            planeId++;
        }
    }
    // 检查对数据切片是否正确
    // sendBuff: param.inputPtr and param.inputSize / 2GB
    // recvBuff: param.outputPtr and param.outputSize / 256MB
    u32 dataTypeSize = 0;
    CHK_RET(SalGetDataTypeSize(param.DataDes.dataType, dataTypeSize));
    HCCL_DEBUG(                                                                                       //
        "zzudongxiang param.inputPtr[%p] param.inputSize[%u] execMem.count[%u] param.outputPtr[%p] "  //
        "param.outputSize[%u] dataTypeSize[%u] param.reduceType[%d]",                                 //
        param.inputPtr, param.inputSize, execMem.count, param.outputPtr, param.outputSize, dataTypeSize,
        param.reduceType  //
    );

    // 构建算法执行模板
    std::unique_ptr<AlgTemplateBase> tempAlg = AlgTemplateRegistry::Instance().GetAlgTemplate(  //
        TemplateType::TEMPLATE_REDUCESCATTER_DB_RING_V2,                                        //
        dispatcher_                                                                             //
    );
    CHK_SMART_PTR_NULL(tempAlg);

    // 准备算法执行模板的参数
    ret = tempAlg->Prepare(                //
        execMem.inputMem,                  //
        execMem.outputMem,                 //
        execMem.count,                     //
        param.DataDes.dataType,            //
        const_cast<Stream&>(param.stream)  //
    );
    CHK_PRT_RET(                                                                               //
        ret != HCCL_SUCCESS,                                                                   //
        HCCL_ERROR(                                                                            //
            "[CollAlignedReduceScatterDoubleRingv2For91093Executor][DoubleRingReduceScatter]"  //
            "Double Ring V2: Reduce Scatter, return[%d]",                                      //
            ret                                                                                //
            ),                                                                                 //
        ret                                                                                    //
    );

    // 注册profiler
    u32 ringIndexOp = COMM_INDEX_0;
    u32 rankSize = level0RingCommInfo.localRankSize;
    ret = tempAlg->RegisterProfiler(                             //
        ((ringIndexOp + 1) << PROF_RINGINDEX_OFFSET_OF_PLANEID)  //
            + (rankSize << PROF_RANKSIZE_OFFSET_OF_PLANEID)      //
            + level0RingCommInfo.localRank,                      //
        PROF_STAGE_1,                                            //
        HCCL_EXEC_STEP_NOT_SET,                                  //
        const_cast<Stream&>(param.stream)                        //
    );
    CHK_PRT_RET(                                                                               //
        ret != HCCL_SUCCESS,                                                                   //
        HCCL_ERROR(                                                                            //
            "[CollAlignedReduceScatterDoubleRingv2For91093Executor][DoubleRingReduceScatter]"  //
            "Double Ring v2: Reduce Scatter, return[%d]",                                      //
            ret                                                                                //
            ),                                                                                 //
        ret                                                                                    //
    );

    // 空拷贝用于后续操作附着
    CHK_RET(AlgTemplateBase::ExecEmptyTask(  //
        execMem.inputMem,                    //
        execMem.outputMem,                   //
        const_cast<Stream&>(param.stream),   //
        dispatcher_                          //
        ));
    ret = RunTemplate(tempAlg, level0RingCommInfo);
    CHK_PRT_RET(                                                                               //
        ret != HCCL_SUCCESS,                                                                   //
        HCCL_ERROR(                                                                            //
            "[CollAlignedReduceScatterDoubleRingv2For91093Executor][DoubleRingReduceScatter]"  //
            "Double Ring v2: Reduce Scatter, return[%d]",                                      //
            ret                                                                                //
            ),                                                                                 //
        ret);
    CHK_RET(AlgTemplateBase::ExecEmptyTask(  //
        execMem.inputMem,                    //
        execMem.outputMem,                   //
        const_cast<Stream&>(param.stream),   //
        dispatcher_                          //
        ));

    HCCL_DEBUG("[CollAlignedReduceScatterDoubleRingv2For91093Executor][KernelRun]zzudongxiang");
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcCommInfo(  //
    std::vector<LevelNSubCommTransport>& opTransport                            //
) {
    TransportMemType inputType = TransportMemType::RESERVED;
    TransportMemType outputType = TransportMemType::RESERVED;
    CHK_RET(CalcTransportMemType(inputType, outputType));
    CHK_RET(CalcLevel0CommInfo(inputType, outputType, opTransport));  // Level0/单节点内: 采用DoubleRingV2拓扑建链
    CHK_RET(CalcLevel1CommInfo(inputType, outputType, opTransport));  // Level1/超节点内: 采用Ring拓扑建链
    CHK_RET(CalcLevel2CommInfo(inputType, outputType, opTransport));  // Level2/超节点间: 采用Ring拓扑建链
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcTransportMemType(  //
    TransportMemType& inputType,                                                        //
    TransportMemType& outputType                                                        //
) {
    if (workflowMode_ == HcclWorkflowMode::HCCL_WORKFLOW_MODE_OP_BASE) {
        inputType = TransportMemType::CCL_INPUT;
        outputType = scratchMemFlag_ ? TransportMemType::SCRATCH : TransportMemType::CCL_OUTPUT;
    } else {
        inputType = TransportMemType::PARAM_INPUT;
        outputType = scratchMemFlag_ ? TransportMemType::SCRATCH : TransportMemType::PARAM_OUTPUT;
    }
    HCCL_INFO(                                                                          //
        "[CollAlignedReduceScatterDoubleRingv2For91093Executor][CalcTransportMemType]"  //
        "tag[%s] inputType[%d], outputType[%d]",                                        //
        tag_.c_str(), inputType, outputType                                             //
    );
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcLevel0CommInfo(  //
    TransportMemType inputType,                                                       //
    TransportMemType outputType,                                                      //
    std::vector<LevelNSubCommTransport>& opTransport                                  //
) {
    CommParaInfo commParaLevel0(COMM_LEVEL0, CommType::COMM_TAG_DOUBLE_RING_V2);
    commParaLevel0.meshSinglePlane = true;
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel0, opTransport[COMM_LEVEL0], inputType, outputType));
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcLevel1CommInfo(  //
    TransportMemType inputType,                                                       //
    TransportMemType outputType,                                                      //
    std::vector<LevelNSubCommTransport>& opTransport                                  //
) {
    CommParaInfo commParaLevel1(COMM_LEVEL1, CommType::COMM_TAG_RING_INNER);
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel1, opTransport[COMM_LEVEL1], inputType, outputType));
    return HCCL_SUCCESS;
}

HcclResult CollAlignedReduceScatterDoubleRingv2For91093Executor::CalcLevel2CommInfo(  //
    TransportMemType inputType,                                                       //
    TransportMemType outputType,                                                      //
    std::vector<LevelNSubCommTransport>& opTransport                                  //
) {
    CommParaInfo commParaLevel2(COMM_LEVEL2, CommType::COMM_TAG_RING_INNER);
    CHK_RET(CalcCommPlaneInfo(tag_, commParaLevel2, opTransport[COMM_LEVEL2], inputType, outputType));
    return HCCL_SUCCESS;
}

REGISTER_EXEC(                                            //
    "AlignedReduceScatterDoubleRingv2For91093Executor",   //
    AlignedReduceScatterDoubleRingv2For91093,             //
    CollAlignedReduceScatterDoubleRingv2For91093Executor  //
);

}  // namespace hccl
