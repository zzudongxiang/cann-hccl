#include "calc_double_ring_v2_transport_req.h"

namespace hccl {
CalcDoubleRingV2TransportReq::CalcDoubleRingV2TransportReq(  //
    std::vector<std::vector<u32>> &subCommPlaneVector,       //
    std::vector<bool> &isBridgeVector,                       //
    u32 userRank                                             //
    )
    : CalcTransportReqBase(subCommPlaneVector, isBridgeVector, userRank) {}

CalcDoubleRingV2TransportReq::~CalcDoubleRingV2TransportReq() {}

HcclResult CalcDoubleRingV2TransportReq::CalcTransportRequest(  //
    std::string const &tag,                                     //
    TransportMemType inputMemType,                              //
    TransportMemType outputMemType,                             //
    CommParaInfo const &commParaInfo,                           //
    std::vector<SingleSubCommTransport> &commTransport,         //
    u32 subUserRankRoot                                         //
) {
    u32 ringSize = subCommPlaneVector_.size();
    // 910B非确定性计算场景，server内MESH组网只需要创建一个commbase平面
    if (commParaInfo.meshSinglePlane == true) {
        ringSize = 1;
    }
    commTransport.resize(ringSize);

    for (u32 ringIndex = 0; ringIndex < ringSize; ringIndex++) {
        if (commParaInfo.commPlane == COMM_LEVEL1 && !isBridgeVector_[ringIndex]) {
            continue;  // 跳出本次循环
        }

        u32 rank = GetSubCollectiveRank(subCommPlaneVector_[ringIndex]);
        if (rank == INVALID_VALUE_RANKID) {
            continue;
        }

        u32 rankSize = subCommPlaneVector_[ringIndex].size();
        SingleSubCommTransport &subCommTransport = commTransport[ringIndex];
        subCommTransport.transportRequests.resize(rankSize);
        // 只有一张卡时不需要建链
        if (rankSize == HCCL_RANK_SIZE_EQ_ONE) {
            HCCL_INFO("comm base needn't to create links, rankSize_[%u].", rankSize);
            return HCCL_SUCCESS;
        }

        for (u32 rankIndex = 0; rankIndex < rankSize; rankIndex++) {
            TransportRequest &tmpTransport = subCommTransport.transportRequests[rankIndex];
            if (rankIndex != rank) {
                tmpTransport.isValid = true;
                tmpTransport.localUserRank = userRank_;
                tmpTransport.remoteUserRank = subCommPlaneVector_[ringIndex][rankIndex];
                tmpTransport.inputMemType = inputMemType;
                tmpTransport.outputMemType = outputMemType;
                tmpTransport.linkType = TransportLinkType::HCCS;
                HCCL_INFO(
                    "[CommFactory][CalcMeshCommInfo] param_.tag[%s] ringIndex[%u], localRank[%u], "
                    "remoteRank[%u], inputMemType[%d], outputMemType[%d]",
                    tag.c_str(), ringIndex, userRank_, tmpTransport.remoteUserRank, inputMemType, outputMemType);
            } else {
                // tmpTransport.isValid = false;
                tmpTransport.isValid = true;
                tmpTransport.localUserRank = userRank_;
                tmpTransport.remoteUserRank
                    = userRank_ % 2 == 0 ? (userRank_ + 1) % rankSize : (userRank_ - 1 + rankSize) % rankSize;
                tmpTransport.inputMemType = inputMemType;
                tmpTransport.outputMemType = outputMemType;
                tmpTransport.linkType = TransportLinkType::SIO;
                HCCL_INFO(
                    "[CommFactory][CalcMeshCommInfo] param_.tag[%s] ringIndex[%u], localRank[%u], "
                    "remoteRank[%u], inputMemType[%d], outputMemType[%d]",
                    tag.c_str(), ringIndex, userRank_, tmpTransport.remoteUserRank, inputMemType, outputMemType);
            }
        }
    }
    return HCCL_SUCCESS;
}

}  // namespace hccl