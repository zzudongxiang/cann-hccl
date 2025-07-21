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
    // 获取网络平面数量
    u32 planeSize = commParaInfo.meshSinglePlane ? 1 : subCommPlaneVector_.size();
    commTransport.resize(planeSize);

    for (u32 planeIndex = 0; planeIndex < planeSize; planeIndex++) {
        // 获取rankSize, DoubleRingV2至少需要 DOUBLE_RING_V2_MIN_RANK_SIZE 个节点
        u32 rankSize = subCommPlaneVector_[planeIndex].size();
        CHK_PRT_RET(                                                                                    //
            rankSize < DOUBLE_RING_V2_MIN_RANK_SIZE,                                                    //
            HCCL_ERROR(                                                                                 //
                "[CalcDoubleRingV2TransportReq]rankSize_[%u] is not support to create double ring v2",  //
                rankSize                                                                                //
                ),                                                                                      //
            HCCL_E_PARA                                                                                 //
        );

        // 准备当前网络平面的链路资源
        SingleSubCommTransport &subCommTransport = commTransport[planeIndex];
        subCommTransport.transportRequests.resize(DOUBLE_RING_V2_MIN_RANK_SIZE);

        // 准备DoubleRingV2的HCCS下一跳链路
        u32 sioPeerRank = userRank_ % 2 == 0 ? (userRank_ + 1) % rankSize : (userRank_ - 1 + rankSize) % rankSize;
        std::map<u32, u32> rankMap = {
            {DOUBLE_RING_V2_HCCS_NEXT_RANK, (userRank_ + 2) % rankSize},             //
            {DOUBLE_RING_V2_HCCS_PREV_RANK, (userRank_ - 2 + rankSize) % rankSize},  //
            {DOUBLE_RING_V2_HCCS_PEER_RANK, sioPeerRank},                            //
            {DOUBLE_RING_V2_SIO_PEER_RANK, sioPeerRank}                              //
        };
        for (auto &rank : rankMap) {
            TransportRequest &transport = subCommTransport.transportRequests[rank.first];
            transport.isValid = true;
            transport.localUserRank = userRank_;
            transport.remoteUserRank = rank.second;
            transport.inputMemType = inputMemType;
            transport.outputMemType = outputMemType;
            if (rank.first == DOUBLE_RING_V2_SIO_PEER_RANK) {
                transport.linkType = TransportLinkType::SIO;
            } else {
                transport.linkType = TransportLinkType::HCCS;
            }
            HCCL_DEBUG(                                                                                       //
                "[CalcDoubleRingV2TransportReq]planeIndex[%u], localRank[%u], remoteRank[%u], linkType[%d]",  //
                planeIndex, userRank_, rank.second, transport.linkType                                        //
            );
        }
    }
    return HCCL_SUCCESS;
}

}  // namespace hccl