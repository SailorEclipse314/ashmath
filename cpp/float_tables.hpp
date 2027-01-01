// Made by make_float_tables.py. Please don't change it by hand.
#pragma once

namespace ash {
namespace flt {

struct Two {   // hi + lo, where lo is too small to change hi
    double hi, lo;
};

// 2**(k/64)
inline constexpr Two EXPS[] = {
    {0x1.0000000000000p+0, 0x0.0p+0}, {0x1.02c9a3e778061p+0, -0x1.19083535b085dp-56},
    {0x1.059b0d3158574p+0, 0x1.d73e2a475b465p-55}, {0x1.0874518759bc8p+0, 0x1.186be4bb284ffp-57},
    {0x1.0b5586cf9890fp+0, 0x1.8a62e4adc610bp-54}, {0x1.0e3ec32d3d1a2p+0, 0x1.03a1727c57b53p-59},
    {0x1.11301d0125b51p+0, -0x1.6c51039449b3ap-54}, {0x1.1429aaea92de0p+0, -0x1.32fbf9af1369ep-54},
    {0x1.172b83c7d517bp+0, -0x1.19041b9d78a76p-55}, {0x1.1a35beb6fcb75p+0, 0x1.e5b4c7b4968e4p-55},
    {0x1.1d4873168b9aap+0, 0x1.e016e00a2643cp-54}, {0x1.2063b88628cd6p+0, 0x1.dc775814a8495p-55},
    {0x1.2387a6e756238p+0, 0x1.9b07eb6c70573p-54}, {0x1.26b4565e27cddp+0, 0x1.2bd339940e9d9p-55},
    {0x1.29e9df51fdee1p+0, 0x1.612e8afad1255p-55}, {0x1.2d285a6e4030bp+0, 0x1.0024754db41d5p-54},
    {0x1.306fe0a31b715p+0, 0x1.6f46ad23182e4p-55}, {0x1.33c08b26416ffp+0, 0x1.32721843659a6p-54},
    {0x1.371a7373aa9cbp+0, -0x1.63aeabf42eae2p-54}, {0x1.3a7db34e59ff7p+0, -0x1.5e436d661f5e3p-56},
    {0x1.3dea64c123422p+0, 0x1.ada0911f09ebcp-55}, {0x1.4160a21f72e2ap+0, -0x1.ef3691c309278p-58},
    {0x1.44e086061892dp+0, 0x1.89b7a04ef80d0p-59}, {0x1.486a2b5c13cd0p+0, 0x1.3c1a3b69062f0p-56},
    {0x1.4bfdad5362a27p+0, 0x1.d4397afec42e2p-56}, {0x1.4f9b2769d2ca7p+0, -0x1.4b309d25957e3p-54},
    {0x1.5342b569d4f82p+0, -0x1.07abe1db13cadp-55}, {0x1.56f4736b527dap+0, 0x1.9bb2c011d93adp-54},
    {0x1.5ab07dd485429p+0, 0x1.6324c054647adp-54}, {0x1.5e76f15ad2148p+0, 0x1.ba6f93080e65ep-54},
    {0x1.6247eb03a5585p+0, -0x1.383c17e40b497p-54}, {0x1.6623882552225p+0, -0x1.bb60987591c34p-54},
    {0x1.6a09e667f3bcdp+0, -0x1.bdd3413b26456p-54}, {0x1.6dfb23c651a2fp+0, -0x1.bbe3a683c88abp-57},
    {0x1.71f75e8ec5f74p+0, -0x1.16e4786887a99p-55}, {0x1.75feb564267c9p+0, -0x1.0245957316dd3p-54},
    {0x1.7a11473eb0187p+0, -0x1.41577ee04992fp-55}, {0x1.7e2f336cf4e62p+0, 0x1.05d02ba15797ep-56},
    {0x1.82589994cce13p+0, -0x1.d4c1dd41532d8p-54}, {0x1.868d99b4492edp+0, -0x1.fc6f89bd4f6bap-54},
    {0x1.8ace5422aa0dbp+0, 0x1.6e9f156864b27p-54}, {0x1.8f1ae99157736p+0, 0x1.5cc13a2e3976cp-55},
    {0x1.93737b0cdc5e5p+0, -0x1.75fc781b57ebcp-57}, {0x1.97d829fde4e50p+0, -0x1.d185b7c1b85d1p-54},
    {0x1.9c49182a3f090p+0, 0x1.c7c46b071f2bep-56}, {0x1.a0c667b5de565p+0, -0x1.359495d1cd533p-54},
    {0x1.a5503b23e255dp+0, -0x1.d2f6edb8d41e1p-54}, {0x1.a9e6b5579fdbfp+0, 0x1.0fac90ef7fd31p-54},
    {0x1.ae89f995ad3adp+0, 0x1.7a1cd345dcc81p-54}, {0x1.b33a2b84f15fbp+0, -0x1.2805e3084d708p-57},
    {0x1.b7f76f2fb5e47p+0, -0x1.5584f7e54ac3bp-56}, {0x1.bcc1e904bc1d2p+0, 0x1.23dd07a2d9e84p-55},
    {0x1.c199bdd85529cp+0, 0x1.11065895048ddp-55}, {0x1.c67f12e57d14bp+0, 0x1.2884dff483cadp-54},
    {0x1.cb720dcef9069p+0, 0x1.503cbd1e949dbp-56}, {0x1.d072d4a07897cp+0, -0x1.cbc3743797a9cp-54},
    {0x1.d5818dcfba487p+0, 0x1.2ed02d75b3707p-55}, {0x1.da9e603db3285p+0, 0x1.c2300696db532p-54},
    {0x1.dfc97337b9b5fp+0, -0x1.1a5cd4f184b5cp-54}, {0x1.e502ee78b3ff6p+0, 0x1.39e8980a9cc8fp-55},
    {0x1.ea4afa2a490dap+0, -0x1.e9c23179c2893p-54}, {0x1.efa1bee615a27p+0, 0x1.dc7f486a4b6b0p-54},
    {0x1.f50765b6e4540p+0, 0x1.9d3e12dd8a18bp-54}, {0x1.fa7c1819e90d8p+0, 0x1.74853f3a5931ep-55},
};

// ln(k/128), from k = 89
inline constexpr Two LOGS[] = {
    {-0x1.741d876c67bb1p-2, -0x1.84a4ee3059583p-56}, {-0x1.68ac83e9c6a14p-2, -0x1.a64eadd740178p-58},
    {-0x1.5d5bddf595f30p-2, 0x1.6541148cbb8a2p-56}, {-0x1.522ae0738a3d8p-2, 0x1.8f7e9b38a6979p-57},
    {-0x1.4718dc271c41bp-2, -0x1.8fb4c14c56eefp-60}, {-0x1.3c25277333184p-2, 0x1.2ad27e50a8ec6p-56},
    {-0x1.314f1e1d35ce4p-2, 0x1.3d69909e5c3dcp-56}, {-0x1.269621134db92p-2, -0x1.e0efadd9db02bp-56},
    {-0x1.1bf99635a6b95p-2, 0x1.12aeb84249223p-57}, {-0x1.1178e8227e47cp-2, 0x1.0e63a5f01c691p-57},
    {-0x1.07138604d5862p-2, -0x1.cdb16ed4e9138p-56}, {-0x1.f991c6cb3b379p-3, -0x1.f665066f980a2p-57},
    {-0x1.e530effe71012p-3, -0x1.2276041f43042p-59}, {-0x1.d1037f2655e7bp-3, -0x1.60629242471a2p-57},
    {-0x1.bd087383bd8adp-3, -0x1.dd355f6a516d7p-60}, {-0x1.a93ed3c8ad9e3p-3, -0x1.bcafa9de97203p-57},
    {-0x1.95a5adcf7017fp-3, -0x1.142c507fb7a3dp-58}, {-0x1.823c16551a3c2p-3, 0x1.1232ce70be781p-57},
    {-0x1.6f0128b756abcp-3, 0x1.8de59c21e166cp-57}, {-0x1.5bf406b543db2p-3, 0x1.1f5b44c0df7e7p-61},
    {-0x1.4913d8333b561p-3, 0x1.0d5604930f135p-58}, {-0x1.365fcb0159016p-3, -0x1.7d411a5b944adp-58},
    {-0x1.23d712a49c202p-3, 0x1.6e38161051d69p-57}, {-0x1.1178e8227e47cp-3, 0x1.0e63a5f01c691p-58},
    {-0x1.fe89139dbd566p-4, 0x1.ac9f4215f9393p-58}, {-0x1.da727638446a2p-4, -0x1.401fa71733019p-58},
    {-0x1.b6ac88dad5b1cp-4, 0x1.0057eed1ca59fp-59}, {-0x1.9335e5d594989p-4, 0x1.478a85704ccb7p-58},
    {-0x1.700d30aeac0e1p-4, 0x1.72566212cdd05p-61}, {-0x1.4d3115d207eacp-4, -0x1.769f42c7842ccp-58},
    {-0x1.2aa04a44717a5p-4, 0x1.d15d38d2fa3f7p-58}, {-0x1.08598b59e3a07p-4, 0x1.dd7009902bf32p-58},
    {-0x1.ccb73cdddb2ccp-5, 0x1.e48fb0500efd4p-59}, {-0x1.894aa149fb343p-5, -0x1.a8be97660a23dp-60},
    {-0x1.466aed42de3eap-5, 0x1.cdd6f7f4a137ep-59}, {-0x1.0415d89e74444p-5, -0x1.c05cf1d753622p-59},
    {-0x1.8492528c8cabfp-6, 0x1.d192d0619fa67p-60}, {-0x1.0205658935847p-6, -0x1.27c8e8416e71fp-60},
    {-0x1.010157588de71p-7, -0x1.46662d417ced0p-62}, {0x0.0p+0, 0x0.0p+0},
    {0x1.fe02a6b106789p-8, -0x1.e44b7e3711ebfp-67}, {0x1.fc0a8b0fc03e4p-7, -0x1.83092c59642a1p-62},
    {0x1.7b91b07d5b11bp-6, -0x1.5b602ace3a510p-60}, {0x1.f829b0e783300p-6, 0x1.33e3f04f1ef23p-60},
    {0x1.39e87b9febd60p-5, -0x1.5bfa937f551bbp-59}, {0x1.77458f632dcfcp-5, 0x1.18d3ca87b9296p-59},
    {0x1.b42dd711971bfp-5, -0x1.eb9759c130499p-60}, {0x1.f0a30c01162a6p-5, 0x1.85f325c5bbacdp-59},
    {0x1.16536eea37ae1p-4, -0x1.79da3e8c22cdap-60}, {0x1.341d7961bd1d1p-4, -0x1.b599f227becbbp-58},
    {0x1.51b073f06183fp-4, 0x1.a49e39a1a8be4p-58}, {0x1.6f0d28ae56b4cp-4, -0x1.906d99184b992p-58},
    {0x1.8c345d6319b21p-4, -0x1.4a697ab3424a9p-61}, {0x1.a926d3a4ad563p-4, 0x1.942f48aa70ea9p-58},
    {0x1.c5e548f5bc743p-4, 0x1.5d617ef8161b1p-60}, {0x1.e27076e2af2e6p-4, -0x1.61578001e0162p-60},
    {0x1.fec9131dbeabbp-4, -0x1.5746b9981b36cp-58}, {0x1.0d77e7cd08e59p-3, 0x1.9a5dc5e9030acp-57},
    {0x1.1b72ad52f67a0p-3, 0x1.483023472cd74p-58}, {0x1.29552f81ff523p-3, 0x1.301771c407dbfp-57},
    {0x1.371fc201e8f74p-3, 0x1.de6cb62af18a0p-58}, {0x1.44d2b6ccb7d1ep-3, 0x1.9f4f6543e1f88p-57},
    {0x1.526e5e3a1b438p-3, -0x1.746ff8a470d3ap-57}, {0x1.5ff3070a793d4p-3, -0x1.bc60efafc6f6ep-58},
    {0x1.6d60fe719d21dp-3, -0x1.caae268ecd179p-57}, {0x1.7ab890210d909p-3, 0x1.be36b2d6a0608p-59},
    {0x1.87fa06520c911p-3, -0x1.bf7fdbfa08d9ap-57}, {0x1.9525a9cf456b4p-3, 0x1.d904c1d4e2e26p-57},
    {0x1.a23bc1fe2b563p-3, 0x1.93711b07a998cp-59}, {0x1.af3c94e80bff3p-3, -0x1.398cff3641985p-58},
    {0x1.bc286742d8cd6p-3, 0x1.4fce744870f55p-58}, {0x1.c8ff7c79a9a22p-3, -0x1.4f689f8434012p-57},
    {0x1.d5c216b4fbb91p-3, 0x1.6e443597e4d40p-57}, {0x1.e27076e2af2e6p-3, -0x1.61578001e0162p-59},
    {0x1.ef0adcbdc5936p-3, 0x1.48637950dc20dp-57}, {0x1.fb9186d5e3e2bp-3, -0x1.caaae64f21acbp-57},
    {0x1.0402594b4d041p-2, -0x1.28ec217a5022dp-57}, {0x1.0a324e27390e3p-2, 0x1.7dcfde8061c03p-56},
    {0x1.1058bf9ae4ad5p-2, 0x1.89fa0ab4cb31dp-58}, {0x1.1675cababa60ep-2, 0x1.ce63eab883717p-61},
    {0x1.1c898c16999fbp-2, -0x1.0e5c62aff1c44p-60}, {0x1.22941fbcf7966p-2, -0x1.76f5eb09628afp-56},
    {0x1.2895a13de86a3p-2, 0x1.7ad24c13f040ep-56}, {0x1.2e8e2bae11d31p-2, -0x1.8f4cdb95ebdf9p-56},
    {0x1.347dd9a987d55p-2, -0x1.4dd4c580919f8p-57}, {0x1.3a64c556945eap-2, -0x1.c68651945f97cp-57},
    {0x1.404308686a7e4p-2, -0x1.0bcfb6082ce6dp-56}, {0x1.4618bc21c5ec2p-2, 0x1.f42decdeccf1dp-56},
    {0x1.4be5f957778a1p-2, -0x1.259b35b04813dp-57}, {0x1.51aad872df82dp-2, 0x1.3927ac19f55e3p-59},
    {0x1.5767717455a6cp-2, 0x1.526adb283660cp-56}, {0x1.5d1bdbf5809cap-2, 0x1.4236383dc7fe1p-56},
    {0x1.62c82f2b9c795p-2, 0x1.7b7af915300e5p-57}, {0x1.686c81e9b14afp-2, -0x1.ddea0f7f58e3dp-57},
};

// sin(k/32)
inline constexpr Two SINES[] = {
    {0x0.0p+0, 0x0.0p+0}, {0x1.ffeaaaeeee86fp-6, -0x1.cd406fb224ae2p-60},
    {0x1.ffaaaeeed4edbp-5, -0x1.2d16d32684b69p-59}, {0x1.7f701032550e4p-4, 0x1.afc2d1800501ap-60},
    {0x1.feaaeee86ee36p-4, -0x1.afcb2bcc6f03bp-59}, {0x1.3eb312c5d66cbp-3, 0x1.47d666b66cb91p-57},
    {0x1.7dc102fbaf2b5p-3, 0x1.5ab50e23c97c3p-59}, {0x1.bc6f84edc6199p-3, 0x1.9c1a56a7b0cabp-57},
    {0x1.faaeed4f31577p-3, -0x1.15d88508e32b8p-57}, {0x1.1c37d64c6b876p-2, 0x1.46076fe0dcff4p-56},
    {0x1.3ad129769d3d8p-2, 0x1.03d550487839ap-63}, {0x1.591bc9fa2f597p-2, 0x1.7c74bac3fe0cbp-57},
    {0x1.7710255764214p-2, -0x1.6ead7314bb6cep-57}, {0x1.94a6be9f546c5p-2, -0x1.69ce13e683f58p-56},
    {0x1.b1d8305321617p-2, -0x1.ae242cb99f519p-56}, {0x1.ce9d2e3d4a51fp-2, -0x1.2fc8a12dae298p-57},
    {0x1.eaee8744b05f0p-2, -0x1.789b43c9b027dp-58}, {0x1.0362939c69955p-1, -0x1.2d8cd78397b01p-55},
    {0x1.110d0c4b69c3bp-1, 0x1.d918998809981p-55}, {0x1.1e7343236574cp-1, 0x1.22a3fa4f41d5ap-56},
    {0x1.2b91dea88421ep-1, -0x1.fa371db216ab0p-55}, {0x1.386597456282bp-1, -0x1.10fada93b07a8p-56},
    {0x1.44eb381cf386bp-1, -0x1.3ed6c1e6a5505p-55}, {0x1.511f9fd7b351cp-1, -0x1.5c0e861c48831p-55},
    {0x1.5cffc16bf8f0dp-1, 0x1.96cb370eb578ap-55}, {0x1.6888a4e134b2fp-1, -0x1.6b7d37644d5e6p-55},
    {0x1.73b7680dea578p-1, -0x1.2248306dc12a2p-56},
};

// cos(k/32)
inline constexpr Two COSINES[] = {
    {0x1.0000000000000p+0, 0x0.0p+0}, {0x1.ffc00155527d3p-1, -0x1.3b54492d89b5bp-55},
    {0x1.ff0015549f4d3p-1, 0x1.328387b99426fp-55}, {0x1.fdc06bf7e6b9bp-1, 0x1.31902b535f8dbp-55},
    {0x1.fc015527d5bd3p-1, 0x1.b68f35094efb8p-55}, {0x1.f9c340a7cc428p-1, 0x1.c5b6b063b7462p-55},
    {0x1.f706bdf9ece1cp-1, -0x1.698c80c36dcb4p-55}, {0x1.f3cc7c3b3d16ep-1, -0x1.21a3ad28a3494p-57},
    {0x1.f01549f7deea1p-1, 0x1.d3c1e99e5cafdp-55}, {0x1.ebe214f76efa8p-1, -0x1.02f9f12ba543ep-55},
    {0x1.e733ea0193d40p-1, -0x1.6428b3546ce13p-55}, {0x1.e20bf49acd6c1p-1, -0x1.660aec7ef636bp-58},
    {0x1.dc6b7eb995912p-1, 0x1.4b364776dcd35p-58}, {0x1.d653f073e4040p-1, -0x1.76236434bec37p-55},
    {0x1.cfc6cfa52ad9fp-1, 0x1.8b5b5508f2a0dp-55}, {0x1.c8c5bf8ce1a84p-1, 0x1.ab3d1a1590123p-56},
    {0x1.c1528065b7d50p-1, -0x1.892111312e828p-55}, {0x1.b96eeef58840ep-1, 0x1.45a3cc78fade0p-58},
    {0x1.b11d04162a4c6p-1, 0x1.1dd561efbc0c2p-56}, {0x1.a85ed4373e02dp-1, 0x1.9be06385ec792p-57},
    {0x1.9f368ed912f85p-1, -0x1.1d200c5791606p-55}, {0x1.95a67e00cb1fdp-1, -0x1.0befda21f862dp-55},
    {0x1.8bb105a5dc900p-1, 0x1.863e03e9474c1p-55}, {0x1.8158a31916d5dp-1, -0x1.de8b90b8228dep-57},
    {0x1.769fec655211fp-1, -0x1.827d5cf8c68c5p-57}, {0x1.6b898fa9efb5dp-1, 0x1.15ac786ccf4b2p-56},
    {0x1.6018526f563dfp-1, 0x1.46ca5e0e432d0p-55},
};

// atan(k/32)
inline constexpr Two ATANS[] = {
    {0x0.0p+0, 0x0.0p+0}, {0x1.ffd55bba97625p-6, -0x1.5ec431444912cp-60},
    {0x1.ff55bb72cfdeap-5, -0x1.c934d86d23f1dp-60}, {0x1.7ee182602f10fp-4, -0x1.cfb654c0c3d98p-58},
    {0x1.fd5ba9aac2f6ep-4, -0x1.cd37686760c17p-59}, {0x1.3d6eee8c6626cp-3, 0x1.61a3b0ce9281bp-57},
    {0x1.7b97b4bce5b02p-3, 0x1.347b0b4f881cap-58}, {0x1.b90d7529260a2p-3, 0x1.17b10d2e0e5abp-61},
    {0x1.f5b75f92c80ddp-3, 0x1.8ab6e3cf7afbdp-57}, {0x1.18bf5a30bf178p-2, 0x1.30ca4748b1bf9p-57},
    {0x1.362773707ebccp-2, -0x1.963a544b672d8p-57}, {0x1.530ad9951cd4ap-2, -0x1.2566480884082p-57},
    {0x1.6f61941e4def1p-2, -0x1.c63aae6f6e918p-56}, {0x1.8b24d394a1b25p-2, 0x1.b6d0ba3748fa8p-56},
    {0x1.a64eec3cc23fdp-2, -0x1.24dec1b50b7ffp-56}, {0x1.c0db4c94ec9f0p-2, -0x1.cc1ce70934c34p-56},
    {0x1.dac670561bb4fp-2, 0x1.a2b7f222f65e2p-56}, {0x1.f40dd0b541418p-2, -0x1.a3992dc382a23p-57},
    {0x1.0657e94db30d0p-1, -0x1.d5b495f6349e6p-56}, {0x1.1255d9bfbd2a9p-1, -0x1.2bdaee1c0ee35p-58},
    {0x1.1e00babdefeb4p-1, -0x1.928df287a668fp-58}, {0x1.2958e59308e31p-1, -0x1.09e73b0c6c087p-56},
    {0x1.345f01cce37bbp-1, 0x1.1021137c71102p-55}, {0x1.3f13fb89e96f4p-1, 0x1.ecf8b492644f0p-56},
    {0x1.4978fa3269ee1p-1, 0x1.2419a87f2a458p-56}, {0x1.538f57b89061fp-1, -0x1.1bb74abda520cp-55},
    {0x1.5d58987169b18p-1, 0x1.0028e4bc5e7cap-57}, {0x1.66d663923e087p-1, -0x1.6ea6febe8bbbap-56},
    {0x1.700a7c5784634p-1, -0x1.8c34d25aadef6p-56}, {0x1.78f6bbd5d315ep-1, 0x1.406a089803740p-55},
    {0x1.819d0b7158a4dp-1, -0x1.bf76229d3b917p-56}, {0x1.89ff5ff57f1f8p-1, -0x1.55b9a5e177a1bp-55},
    {0x1.921fb54442d18p-1, 0x1.1a62633145c07p-55},
};

// erf(x)/x in powers of x**2
inline constexpr double ERF[] = {
    0x1.20dd750429b6dp+0, -0x1.812746b0379e7p-2, 0x1.ce2f21a042be2p-4, -0x1.b82ce31288b51p-6,
    0x1.565bcd0e6a53fp-8, -0x1.c02db40040b86p-11, 0x1.f9a326f9b89b7p-14, -0x1.f4d25c3e0c2ebp-17,
    0x1.b9e6c9dc651a3p-20, -0x1.5f742ec43e71ap-23, 0x1.fcc5720624c1cp-27, -0x1.51d7181c5d36dp-30,
    0x1.9e6ad5e55a730p-34, -0x1.d8453cb0c46eap-38, 0x1.f683ae4a97007p-42, -0x1.f56f071a885cfp-46,
    0x1.d70b3537f4765p-50, -0x1.a2007af3447f6p-54, 0x1.5f7919bc67b8cp-58, -0x1.18cc8a061c479p-62,
};

// exp(x**2)*erfc(x)*(1 + 2*x) in Chebyshev polynomials of (x - 4)/(x + 4)
inline constexpr double ERFC[] = {
    0x1.2d6f89fde5d31p+1, -0x1.dbd7f406f0499p-8, -0x1.4cdca869ad5c3p-4, 0x1.ec465395e4195p-5,
    -0x1.d71abf3cb584ep-6, 0x1.5b32ddd011bcbp-7, -0x1.9b29d047b35d8p-9, 0x1.86ef5f940a354p-11,
    -0x1.1f3f05651159ap-13, 0x1.204c1fa3be6c7p-16, -0x1.804fd072268f5p-21, -0x1.04813a1b8a43fp-22,
    0x1.df061781bececp-25, -0x1.216acaa8bc34bp-29, -0x1.421950d8f4ea7p-30, 0x1.a3fa2e79e6fdep-33,
    0x1.efb3e315738f5p-37, -0x1.e59f50c0d2a6dp-38, 0x1.9ce35d0f342aap-44, 0x1.e31cd1e31c253p-43,
    -0x1.091c39299cbc7p-46, -0x1.e08757ddb404fp-48, 0x1.b09c53938c643p-51, 0x1.ffeb28f8a7c30p-53,
    -0x1.246d137a7141bp-55, -0x1.2e4a1567a7226p-57, 0x1.6fbfbc73f7b96p-60, 0x1.8d6f440511baap-62,
    -0x1.b411c16d4cba7p-65, -0x1.1cb3e3e1746b2p-66, 0x1.d2406ab0a8d7ap-70, 0x1.ad67d89f3b5f0p-71,
    -0x1.7887f04c5dd0bp-75, -0x1.488389e59409fp-75,
};

// ln(gamma(2 + x)) in powers of x, from x**1
inline constexpr double LOG_GAMMA[] = {
    0x1.b0ee6072093cep-2, 0x1.4a34cc4a60fa6p-2, -0x1.13e001a557607p-4, 0x1.51322ac7d8483p-6,
    -0x1.e404fc218f5f2p-8, 0x1.7add6eadb6c30p-9, -0x1.38ac5c2bf8e08p-10, 0x1.0b36af86396e9p-11,
    -0x1.d3fd4c76d2fc8p-13, 0x1.a127b0f17d65ap-14, -0x1.78de5bd7c81efp-15, 0x1.580dcee66eb02p-16,
    -0x1.3cbc963ce2243p-17, 0x1.2597a39f34aacp-18, -0x1.11b2eb7679541p-19, 0x1.0064cdeb22f0fp-20,
    -0x1.e2600d93cfd2fp-22, 0x1.c76bbb3f07a4dp-23, -0x1.af5a6cbbf8a97p-24, 0x1.99b93c2070b0fp-25,
    -0x1.862c734df3eacp-26, 0x1.7469daccfadcdp-27, -0x1.6434a8447aeadp-28, 0x1.555a877ffd2c3p-29,
    -0x1.47b1679258d0ep-30, 0x1.3b15d2b2fc10cp-31, -0x1.2f69a9fabe3e0p-32, 0x1.24932a337434cp-33,
    -0x1.1a7c26ec2523cp-34, 0x1.11116e693ed98p-35,
};

// The first 1216 binary digits of 2/pi
inline constexpr unsigned long long TWO_OVER_PI[] = {
    0xa2f9836e4e441529ull, 0xfc2757d1f534ddc0ull, 0xdb6295993c439041ull, 0xfe5163abdebbc561ull,
    0xb7246e3a424dd2e0ull, 0x06492eea09d1921cull, 0xfe1deb1cb129a73eull, 0xe88235f52ebb4484ull,
    0xe99c7026b45f7e41ull, 0x3991d639835339f4ull, 0x9c845f8bbdf9283bull, 0x1ff897ffde05980full,
    0xef2f118b5a0a6d1full, 0x6d367ecf27cb09b7ull, 0x4f463f669e5fea2dull, 0x7527bac7ebe5f17bull,
    0x3d0739f78a5292eaull, 0x6bfb5fb11f8d5d08ull, 0x56033046fc7b6babull,
};

}  // namespace flt
}  // namespace ash
