// Gerado por SmartLighting.ML; não edite os pesos manualmente.
// Fonte: model.json (persistent_activity, 640 dias).
// SHA-256 do JSON: 83382739abdce5b5a4c58aad6c57338f769ed410bf9e0d821f4e4cfd0529cf4c
// SHA-256 da política: 90eb58a95b9adaf1745fb47ff3ed517b3f343406ab7dc1b648bcf7149bb7cffe
// Experimento: synthetic_730_days_v1; semente: 42.
// SHA-256 da configuração: 454f67e876338be708bae899483752e2bf2cf19e95856baca8a3102c61ee4adc
// SHA-256 da seleção: 3c39802ed27d30b831a5466d85fd60e5f90c72ee5d8b805388224c79604889be
// SHA-256 do relatório de treino: 2bcb3db92fa2da51317b72d7af4e859bded812bb984209fbc77529d9eb039e4d
// SHA-256 da topologia: e626b6ef2ffee9d4f5d5b44b5d273ce323745aecd716fe9ac22dab09ff476ec7
// SHA-256 do teste development: 0f5fedb729bd7b4886ab5d22159c2034b6f80099d91506d4072852c9c246c4d2
// SHA-256 do teste persistent_activity: e310755e9517fd204581dc7eab2491a7c02b54b4796d0f6f7387ced07b1a5609
#pragma once

namespace ActivityModelWeights {
constexpr int WeightCount = 27;
constexpr int InterceptIndex = 0;
constexpr int HourStartIndex = 1;
constexpr int WeekendIndex = 25;
constexpr int Previous30mIndex = 26;

constexpr double StandardAt = 0.05;
constexpr double HighAt = 0.3;
constexpr int LowPwm = 10;
constexpr int StandardPwm = 20;
constexpr int HighPwm = 40;

constexpr double Values[WeightCount] = {
    -2.0791777025626694,  // intercept
    -0.7356233358905558,  // hour_0
    -0.925037423708924,  // hour_1
    -1.0219123038833577,  // hour_2
    -1.090062097770348,  // hour_3
    -0.9434227389883783,  // hour_4
    -0.42722383334411324,  // hour_5
    0.08608202998688624,  // hour_6
    0.46709588249429523,  // hour_7
    0.3583841710822967,  // hour_8
    0.036221437352493786,  // hour_9
    0.018220293126885487,  // hour_10
    0.14304512033976027,  // hour_11
    0.3067422108630575,  // hour_12
    0.08563079726825717,  // hour_13
    0.01243845390450235,  // hour_14
    0.1396697689019588,  // hour_15
    0.3070496538370134,  // hour_16
    0.6050921589005283,  // hour_17
    0.7953885449978245,  // hour_18
    0.8660482271084009,  // hour_19
    0.7526440409169006,  // hour_20
    0.46686694549235774,  // hour_21
    0.044566862517665645,  // hour_22
    -0.34790426748585124,  // hour_23
    -0.1368984532086628,  // weekend
    0.30419586716652086,  // log1p_previous_30m_count
};
}  // namespace ActivityModelWeights
