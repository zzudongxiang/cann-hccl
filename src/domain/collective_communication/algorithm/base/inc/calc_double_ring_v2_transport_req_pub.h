#pragma once

#include "calc_transport_req_base.h"

namespace hccl {
#define DOUBLE_RING_V2_MIN_RANK_SIZE 4
#define DOUBLE_RING_V2_HCCS_NEXT_RANK 0
#define DOUBLE_RING_V2_HCCS_PREV_RANK 1
#define DOUBLE_RING_V2_HCCS_PEER_RANK 2
#define DOUBLE_RING_V2_SIO_PEER_RANK 3

class CalcDoubleRingV2TransportReq : public CalcTransportReqBase {
   public:
    explicit CalcDoubleRingV2TransportReq(                  //
        std::vector<std::vector<u32>> &subCommPlaneVector,  //
        std::vector<bool> &isBridgeVector,                  //
        u32 userRank                                        //
    );

    ~CalcDoubleRingV2TransportReq();

    HcclResult CalcTransportRequest(                         //
        std::string const &tag,                              //
        TransportMemType inputMemType,                       //
        TransportMemType outputMemType,                      //
        CommParaInfo const &commParaInfo,                    //
        std::vector<SingleSubCommTransport> &commTransport,  //
        u32 subUserRankRoot = INVALID_VALUE_RANKID           //
        ) override;
};
}  // namespace hccl
