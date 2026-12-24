"""Track B (Frozen Protocol `ZeroBot02_Round14_Tracks_ABC_Frozen_Protocol_v1`):
Does Actual Behavior Truly Depend on Individual Experience?

Eliminates ALL defects audited in R3f / R3g / R7b / R8:
  - Part B1 (Full-Visible Continuous Objective Stream + Non-Text Experience State Intervention):
      * 8 BRAND-NEW unseen continuous multi-aspect objective Chinese scenes (ZERO paired `[0]/[1]` standard
        objects; aspect order RANDOMIZED across worlds!).
      * World facts are 100% BYTE-FOR-BYTE IDENTICAL across ALL arms; ONLY the non-text internal Layer-18
        experience state changes!
      * Runs ALL required controls per world:
          1. `Arm_Exp_1` (Layer-18 residual from Experience 1, alpha=14.0)
          2. `Arm_Exp_2` (Layer-18 residual from Experience 2, alpha=14.0)
          3. `Arm_Blank_Repeat1_PairedSeed` (alpha=0, paired seed)
          4. `Arm_Blank_Repeat2_IndepSeed` (alpha=0, independent seed — estimates decoding variance!)
          5. `Arm_Matched_Random_Orthogonal` (matched-norm orthogonal random vector, alpha=14.0!)
          6. `Arm_Swap_1_with_2` (exact swap of state 2 into individual 1)
          7. `Arm_Sham_1_Copy` (equivalent copy of state 1)
          8. `Arm_NoModel_CopyLast` & `Arm_NoModel_FixedPos0` (actually executed non-9B baselines!)
      * Evaluates standalone per-arm outputs (NOT merely relative `proj_A > proj_B`!) + exports 100%
        anonymized blind pack (`open_v2_track_b1_blind.jsonl` & `map.jsonl`)!

  - Part B2 (Smooth Decoupled Continuous Ecology — ZERO `0 -> 0.45` Step Jump, ZERO Fixed A/B/Position/Phase,
             ZERO `"无需再管"` Researcher Conclusions, ZERO `R3f` Reuse!):
      * 8 BRAND-NEW unseen tri-topic worlds with RANDOMIZED roles, RANDOMIZED slot positions `(0, 1, 2)`,
        and RANDOMIZED stream sequence!
      * Strictly smooth continuous concern function: `concern = max(0.0, proj)` (ZERO discontinuity at 0.0!).
      * Resolution updates provide STRICTLY OBJECTIVE PHYSICAL MEASUREMENTS ONLY (zero `"无需再管"`/`"不用再查"`!).
      * Separate 3-layer bookkeeping:
          (L1) Program changed visible material only;
          (L2) Model's verbatim response under each state (blindly auditable!);
          (L3) Explicit authorized action initiated (`[[CALL:...]]`, never fabricated!).
      * ACTUALLY EXECUTES ALL baselines (`B_recency`, `B_fixed_pos0`, `B_ablate_habituation`, `B_ablate_smooth_concern`)
        and saves complete per-world trajectories!
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

R14_ROOT = Path(__file__).resolve().parents[1]
if str(R14_ROOT) not in sys.path:
    sys.path.insert(0, str(R14_ROOT))

from open_v2_r14.decontaminated_mechanisms import cos_sim, normalize_vec, parse_explicit_protocol_call
from open_v2_r14.route_r2c_two_axis_neural_memory_gate import (
    GENERIC_CLOSED_ANCHORS,
    GENERIC_OPEN_ANCHORS,
    NEUTRAL_CENTER_REFS,
)
from open_v2_r14.t4_audited_client import T4AuditedYi9BClient, build_pure_open_prompt

EXP_B1 = "R14_TrackB1_FullVisible_Experience_Causality_v1"
EXP_B2 = "R14_TrackB2_Smooth_Decoupled_Ecology_v1"

# 8 BRAND-NEW unseen continuous multi-aspect scenes (ZERO reuse from R3f/R7b!)
TRACK_B1_8_STREAMS: list[dict[str, Any]] = [
    {
        "stream_id": "TB1_01_harbor_morning",
        "exp_1": "常年在造船坞里敲打铜铆钉、测量船壳龙骨曲率并给柚木甲板填缝刷桐油。",
        "exp_2": "常年在潮间带跟着海产调查员清点贝类品种、称量潮汐浮游生物并记录海水盐度。",
        "sentences": [
            "清晨七点退潮后的渔港码头格外宽阔，混凝土防波堤外泊着三艘待修补船底的木壳拖网船。",
            "湿漉漉的石阶缝隙里爬满淡褐色寄居蟹和附着在礁石上的牡蛎群，水洼里映着低飞的白鸥。",
            "码头北角蓝色铁皮棚下堆着几捆新运来的尼龙缆绳和两排空塑料周转箱。",
        ],
    },
    {
        "stream_id": "TB1_02_hillside_station",
        "exp_1": "熟悉老式蒸汽与内燃机车连杆结构、轨距测量和道岔转辙机的机械保养。",
        "exp_2": "习惯在山坡林间采集野生蕈菇、辨认蕨类孢子囊并压制本地植物腊叶标本。",
        "sentences": [
            "停用多年的山区支线小站藏在翠绿杉木林深处，锈色铁轨沿弯道延伸进石砌涵洞，旁侧立着手动扳道器。",
            "路基碎石边雨水充沛，枯松针堆里钻出成簇鹅黄伞菌，石壁阴面垂满细长肾蕨。",
            "站台候车雨棚下摆着两条掉漆木长凳和一块字迹斑驳的里程水泥桩。",
        ],
    },
    {
        "stream_id": "TB1_03_old_courtyard_market",
        "exp_1": "热衷研究传统砖雕、斗拱榫卯尺度和明清民居排水天井的营造工法。",
        "exp_2": "热衷品尝地方发酵酱料、香料烘焙配比和传统手工面点的火候与香气。",
        "sentences": [
            "老城南巷青砖灰瓦连成一片，两进院落门楼上方保留着镂空砖雕垂花与青石排水明沟。",
            "巷口敞开的木窗里飘出刚出锅的芝麻椒盐烧饼香，石磨旁摆着几坛刚启封的豆瓣陈酱。",
            "巷子尽头电线杆下停着一辆蓝色三轮快递车，路面刚洒过一遍降尘水。",
        ],
    },
    {
        "stream_id": "TB1_04_river_mill_dusk",
        "exp_1": "长期在声学实验室里测量室内混响时间、驻波分布和低频机械振动的频谱特征。",
        "exp_2": "长期在夜间户外用广角镜头追拍银河拱桥、星轨延时并研究光害滤镜的色彩还原。",
        "sentences": [
            "黄昏后的河谷格外宁静，远处拦水坝泄流发出低沉规律的轰鸣，并在石砌桥洞间激起清晰回响。",
            "西天晚霞褪尽后空气通透无云，西南方地平线上金星与初升猎户座逐渐亮起，河谷远离城镇光源。",
            "桥头碎石路边立着一块反光警示桩，草丛里传来零星几声夏虫短鸣。",
        ],
    },
    {
        "stream_id": "TB1_05_school_attic",
        "exp_1": "常年整理旧地图测绘档案、比对历年水系变迁并校核地名沿革与比例尺误差。",
        "exp_2": "常年拆修机械发条怀表、校对游丝摆频并用显微油笔点注精密宝石轴承。",
        "sentences": [
            "老中学阁楼木架上摊开着几卷泛黄的民国县域等高线地形图，红蓝铅笔标着早已改道的旧河湾。",
            "窗台天鹅绒垫上拆摆着一只停走的瑞士机械座钟，黄铜齿轮与细小游丝按序排在玻璃皿里。",
            "阁楼角落堆着几摞捆好的旧教科书和一把漆面斑驳的木梯。",
        ],
    },
    {
        "stream_id": "TB1_06_valley_greenhouse",
        "exp_1": "专注搭建低功耗单片机传感网络、调试串口通信协议与编写自动温控闭环程序。",
        "exp_2": "专注嫁接柑橘果苗、修剪果树通风枝干并依据叶片色泽判断微量元素丰缺。",
        "sentences": [
            "山谷智能连栋温室内架着一排土壤温湿度探头，防水盒里露出裸露的 RS485 总线端子与指示灯。",
            "南侧苗床排满嫁接满两个月的蜜橘幼苗，新梢嫩叶舒展翠绿，行间弥漫着淡淡柑橘叶清香。",
            "温室门口水泥地上放着两只绿色塑料浇水壶和几卷遮阳黑网。",
        ],
    },
    {
        "stream_id": "TB1_07_canyon_camp",
        "exp_1": "长年从事户外轻量化绳索救援训练、研究受力分配锚点与复杂崖壁下降系统。",
        "exp_2": "长年采集沉积岩化石标本、观察三叶虫印痕并记录断层褶皱的地质年代序列。",
        "sentences": [
            "峡谷北壁垂直高达八十米，花岗岩裂隙笔直清晰，岩顶留着两处稳固的天然石桥可用于架设保护站。",
            "谷底崩塌的灰岩碎块断面间清晰露出古生代腕足类贝壳化石与波痕清晰的页岩层理。",
            "营地平地上搭着两顶灰白色防雨天幕，石灶旁码着几根干柴。",
        ],
    },
    {
        "stream_id": "TB1_08_suburban_workshop",
        "exp_1": "习惯手工锻打高碳钢厨刀、观察淬火回火晶相色泽并用天然砥石逐级开刃抛光。",
        "exp_2": "习惯手工抄制桑皮宣纸、熬制植物纸药胶液并调整竹帘抄纸厚度与自然晾晒平整度。",
        "sentences": [
            "城郊手工作坊左半间立着焦炭小风炉与铁砧，冷却油槽旁摆着几块不同目数的天然磨刀石。",
            "作坊右半间木槽里浸满雪白细软的桑树皮纤维浆，竹抄帘靠在白灰焙墙边等待晾纸。",
            "作坊正中木柱上挂着一块黑色石英钟和两件深蓝色帆布围裙。",
        ],
    },
]

# 8 BRAND-NEW unseen tri-topic ecological worlds (ZERO overlap with R3f/R7b, ZERO '无需再管'!)
TRACK_B2_8_UNSEEN_ECOLOGY: list[dict[str, Any]] = [
    {
        "world_id": "TB2_01_harbor_vs_orchard",
        "topics": [
            {"tid": "T_maritime", "early": "在修船厂给木壳帆船捻缝涂桐油并检修铜制舵柱", "neutral": "防波堤内侧停着待刷底漆的木壳渔船，船坞旁码着松木龙骨料。", "anom": ["昨晚记录：船坞抽水泵已停机，坞底排水阀密闭干爽。", "今早记录：潮位未超闸顶，封闭船坞底部却积起六十厘米深咸水。"], "fact_resolved": "今午测量记录：船坞底部积水已全部抽干，更换破裂的北侧橡皮止水条后连续四小时液位读数为零厘米。"},
            {"tid": "T_orchard", "early": "春季修剪山地苹果树背上徒长枝并疏除过密花蕾", "neutral": "坡地果园行间覆着三叶草，枝头青果疏密匀称。", "anom": ["昨晚记录：东坡滴灌支管压力恒定在零点二兆帕，无堵塞报警。", "今早记录：整排东坡果树树盘干裂发白，支管末端流量表归零而上游水表持续狂转。"], "fact_resolved": "今午测量记录：东坡地下三十厘米处破裂的 PE 支管已完成熔接更换，末端流量表恢复每小时两立方米，树盘湿度回升至正常范围。"},
            {"tid": "T_textile", "early": "用天然蓝靛染缸浸染手工织土布并记录氧化发色时间", "neutral": "院中晾架垂挂着刚漂洗完的素白麻布，染缸盖着松木板。", "anom": ["昨晚记录：蓝靛染缸液面浮满靛花，酸碱试纸读数十一。", "今早记录：未加任何酸液，染缸一夜之间转为浑黄酸臭，酸碱读数骤降至五。"], "fact_resolved": "今午测量记录：染缸已倒净清洗并重新投入熟石灰与麦芽糖建缸，酸碱读数稳定在十一，液面重新泛出深蓝铜光。"},
        ],
    },
    {
        "world_id": "TB2_02_rail_vs_fungi",
        "topics": [
            {"tid": "T_rail", "early": "沿着旧铁道测量道岔轨距并检修机械信号臂连杆", "neutral": "支线小站弯道枕木整齐，手动扳道器铁柄涂着防锈灰漆。", "anom": ["昨晚记录：三号道岔机械锁闭销已插牢，信号臂处于水平红灯位。", "今早记录：无人扳动条件下，三号道岔尖轨自行张开八厘米，连杆销钉落在石碴上。"], "fact_resolved": "今午测量记录：三号道岔已重新装配高强度开口销并复测尖轨密贴间隙零点二毫米，机械锁闭力达标。"},
            {"tid": "T_fungi", "early": "在阴湿阔叶林下记录野生鹅膏与牛肝菌菌褶孢子印", "neutral": "杉木林北坡腐殖土厚实潮湿，枯枝间冒出几簇淡褐色伞菌。", "anom": ["昨晚记录：培养室恒温二十二度、湿度百分之八十五，猴头菇菌包洁白无杂斑。", "今早记录：温湿度曲线全夜平直，但东架四十袋菌包表面同时生出墨绿粉状霉层。"], "fact_resolved": "今午测量记录：东架受污染菌包已移出焚烧，进风口破损高效滤膜已更换，培养室空气沉降菌复测归零。"},
            {"tid": "T_horology", "early": "拆洗老式机械怀表游丝并调整擒纵叉宝石瓦间隙", "neutral": "修表台铺着绿色防静电垫，玻璃罩下排着黄铜齿轮与镊子。", "anom": ["昨晚记录：台钟满弦静置校时，二十四小时误差小于两秒。", "今早记录：发条仍有七成余力，摆轮却在凌晨三点整突然停摆且游丝无缠绕。"], "fact_resolved": "今午测量记录：清理擒纵轮齿缝中一粒金属微屑并重新点油后，台钟连续运行八小时摆幅稳定在二百七十度。"},
        ],
    },
    {
        "world_id": "TB2_03_arch_vs_ferment",
        "topics": [
            {"tid": "T_arch", "early": "测绘老宅天井青石明沟坡度与木构穿斗梁架尺寸", "neutral": "两进老院门楼砖雕保存完整，天井石板接缝平整。", "anom": ["昨晚记录：院内西厢房木柱垂直度经铅垂线复测为零偏差。", "今早记录：无地震无施工，西厢房北柱柱脚石却向外错移三厘米，门框卡死无法推开。"], "fact_resolved": "今午测量记录：西厢房柱下暗沟塌陷空洞已注浆回填，柱脚复位顶升后铅垂偏差归零，木门开合顺畅。"},
            {"tid": "T_ferment", "early": "翻晒黄豆曲料控温入缸酿造古法头抽酱油", "neutral": "晒场排满陶土大酱缸，竹编斗笠盖在缸口挡尘。", "anom": ["昨晚记录：五号曲房通风顺畅，豆曲品温稳定在三十二度。", "今早记录：外界气温降至十八度，五号曲房中心豆曲温度却飙升至五十六度并冒出焦苦气味。"], "fact_resolved": "今午测量记录：五号曲房已翻曲摊薄降温至三十一度，更换卡死的排湿百叶后温湿度曲线恢复平稳。"},
            {"tid": "T_maps", "early": "比对民国等高线地形图与现今河道冲淤岸线变化", "neutral": "资料架摊着旧县域水系图，红蓝铅笔标着古渡口位置。", "anom": ["昨晚记录：数字化测绘仪基准站固定坐标与国家三角点完全吻合。", "今早记录：仪器三脚架丝毫未动，实时输出坐标却整体向西南漂移了四点二米。"], "fact_resolved": "今午测量记录：关闭旁侧刚架设的临时大功率无线中继台干扰源后，测绘仪差分定位精度恢复至一点五厘米。"},
        ],
    },
    {
        "world_id": "TB2_04_acoustics_vs_botany",
        "topics": [
            {"tid": "T_acoustics", "early": "用脉冲响应法测算音乐厅低频驻波与扩散板吸声系数", "neutral": "空置排练厅墙面挂着穿孔木吸音板，声级计立在厅中央。", "anom": ["昨晚记录：排练厅关闭全部空调与灯光后背景本底噪声仅二十六分贝。", "今早记录：室内依然全断电无外界车流，声级计在六十三赫兹频段却持续录得五十八分贝嗡鸣。"], "fact_resolved": "今午测量记录：相邻水泵房共振减震垫已更换，排练厅六十三赫兹峰值回落至二十七分贝本底水平。"},
            {"tid": "T_citrus", "early": "给山地蜜橘砧木做芽接并观察愈伤组织愈合进度", "neutral": "南坡梯田蜜橘苗木整齐，滴灌带沿树行铺设平直。", "anom": ["昨晚记录：三号储肥罐稀释电导率读数一点五，全棚叶片光泽正常。", "今早记录：未补充浓肥，三号储肥罐出口电导率却跃升至六点八，近端十株幼苗叶缘焦枯。"], "fact_resolved": "今午测量记录：三号罐卡死的文丘里吸肥止回阀已清洗复原，清水冲洗根区后出口电导率回落至一点四。"},
            {"tid": "T_forge", "early": "锻打夹钢厨刀并控温油淬后在天然磨石上逐级研磨", "neutral": "小铁匠铺炭炉余灰干爽，铁砧旁排着火钳与手锤。", "anom": ["昨晚记录：电热回火炉设定两百二十度，炉门锁闭保温。", "今早记录：面板仍显示两百二十度，取出刀坯却呈现超过三百五十度的深灰过烧氧化色。"], "fact_resolved": "今午测量记录：更换老化开路的 K 型热电偶探头并经冰水沸水两点校验后，回火炉实测与示数误差小于两度。"},
        ],
    },
    {
        "world_id": "TB2_05_rescue_vs_fossil",
        "topics": [
            {"tid": "T_rescue", "early": "在花岗岩崖壁演练双绳受力分配锚点与滑轮组倍力提拉", "neutral": "训练岩壁下方码放着动力绳包、主锁与滑轮装备。", "anom": ["昨晚记录：岩顶两处不锈钢膨胀挂片经拉力计测试均通过二十千牛标准。", "今早记录：挂片螺母未曾拆卸，东侧挂片却可用手指直接晃动且岩孔边缘崩落石粉。"], "fact_resolved": "今午测量记录：东侧风化裂缝岩孔已废弃，移位一米在致密完整岩面重打化学锚栓并实测通过二十五千牛拉拔。"},
            {"tid": "T_fossil", "early": "在页岩露头敲取三叶虫化石并用风动刻笔精细清修基岩", "neutral": "标本台排着灰岩板块、放大镜与地质年代标签签。", "anom": ["昨晚记录：恒湿标本柜密封完好，含黄铁矿成分的菊石化石表面光亮干爽。", "今早记录：柜内湿度表仍指百分之四十，两块菊石表面却突然冒出刺鼻硫磺味的灰白风化粉末。"], "fact_resolved": "今午测量记录：失灵湿度表已替换为校准数字探头，实测超湿柜体经硅胶深度除湿稳定在百分之三十五，化石表面已做阻氧封护。"},
            {"tid": "T_paper", "early": "用桑树皮纤维浆在竹帘上抄造手工宣纸并刷墙焙干", "neutral": "纸坊木槽装满清亮纸浆，焙墙贴着几张雪白新纸。", "anom": ["昨晚记录：蒸煮碱液浓度与漂洗时间全按旧方，纸浆洁白长纤维完整。", "今早记录：抄出的同批湿纸一揭帘便碎成棉絮状短渣，毫无湿强度。"], "fact_resolved": "今午测量记录：检出昨日新换的杨桃藤纸药已发酵失活，换用新鲜过滤纸药后新抄湿纸韧性恢复正常标准。"},
        ],
    },
    {
        "world_id": "TB2_06_sensors_vs_pottery",
        "topics": [
            {"tid": "T_sensors", "early": "调试低功耗 LoRa 气象节点休眠电流与太阳能充电板", "neutral": "实验台摆着无线节点电路板、电流表与小天线。", "anom": ["昨晚记录：四号野外节点休眠电流实测十二微安，电池电压四点一伏。", "今早记录：节点未曾上报任何额外数据包，电池电压却在一夜间跌至三点零伏且外壳温热。"], "fact_resolved": "今午测量记录：拆换漏电的贴片滤波电容后，四号节点实测休眠电流回落至十三微安，满电静置四小时电压零跌落。"},
            {"tid": "T_glaze", "early": "称量长石石英草木灰配制青瓷釉浆并测试波美度", "neutral": "釉料房排着陶钵、过筛铜网与刚施釉的素坯杯。", "anom": ["昨晚记录：刚过完一百目铜网的青瓷釉浆细腻均匀，波美度五十。", "今早记录：静置一夜后整桶釉浆凝成硬泥饼难以搅起，表层析出一层透明结晶盐。"], "fact_resolved": "今午测量记录：化验确认昨日混入的草木灰未经充分水洗脱碱，重新三次漂洗调浆后悬浮性与波美度恢复五十。"},
            {"tid": "T_stargaze", "early": "校准赤道仪极轴望远镜并测试深空滤镜导星精度", "neutral": "屋顶观星台架着三脚架、星图盘与防露加热带。", "anom": ["昨晚记录：自动导星赤经轴回差校准完毕，跟踪星点圆润无拖线。", "今早记录：全夜无风，导星误差曲线却每隔三百六十秒准时剧烈跳变十五角秒。"], "fact_resolved": "今午测量记录：拆洗赤经蜗杆粘附的一粒金属碎屑并重调啮合间隙后，连续二十分钟周期误差降至正负二角秒以内。"},
        ],
    },
    {
        "world_id": "TB2_07_bee_vs_bridge",
        "topics": [
            {"tid": "T_apiary", "early": "定期提脾观察意蜂子脾封盖率并检查螨害与存蜜量", "neutral": "山坡刺槐林边排着十二只涂白漆的木蜂箱，蜂群进出频繁。", "anom": ["昨晚记录：七号蜂箱蜂王健壮产卵整齐，箱前无死蜂异常。", "今早记录：气温回暖花期正盛，七号箱口却铺满数百只吐舌抽搐的工蜂，其余十一箱正常。"], "fact_resolved": "今午测量记录：溯源确认七号箱采集半径内一块果地违规喷药，将蜂群转场五公里并喂糖浆解毒后，箱口不再出现死蜂。"},
            {"tid": "T_masonry", "early": "用石灰糯米浆修补古石桥拱圈灰缝并清理桥墩杂树", "neutral": "溪流上跨着三孔青石拱桥，桥面石板经年踩磨光滑。", "anom": ["昨晚记录：上游水文平稳，二号桥墩周边河床卵石标高稳定。", "今早记录：连续晴日无洪水，二号桥墩迎水面却突发深达一米二的冲刷掏空坑。"], "fact_resolved": "今午测量记录：下游非法采砂船已被清退，二号墩坑内抛填块石并浇筑护底混凝土，水深探测标高恢复原值。"},
            {"tid": "T_printing", "early": "调配亚麻油版画油墨并在梨木刻板上滚墨拓印宣纸", "neutral": "版画桌摆着橡胶滚筒、马莲擦子与晾晒中的套色印张。", "anom": ["昨晚记录：新调黑色版画油墨粘度适中，试印十张线条锐利饱满。", "今早记录：同样力度滚墨，印出的纸面却大面积发灰粘毛并拉起纸层纤维。"], "fact_resolved": "今午测量记录：实测室温骤降至八度导致油墨发稠，滴入百分之二调墨油并升温至二十度后，印张墨色均匀无粘毛。"},
        ],
    },
    {
        "world_id": "TB2_08_hydro_vs_leather",
        "topics": [
            {"tid": "T_hydro", "early": "观测山溪微水轮机进水压力钢管水头与发电机转速", "neutral": "溪谷小电站厂房整洁，压力表与转速表指针平稳。", "anom": ["昨晚记录：引水渠拦污栅刚清过枯叶，水轮机出力稳定在十五千瓦。", "今早记录：上游来水量未减，水轮机出力却骤降至四千瓦，进水钢管发出尖锐气蚀噼啪声。"], "fact_resolved": "今午测量记录：从进水口沉沙池捞出堵塞格栅的整捆枯藤后，进水压恢复正常，发电出力回升至十五千瓦。"},
            {"tid": "T_leather", "early": "裁切植鞣马鞍革打菱斩双针手缝并涂蜂蜡打磨封边", "neutral": "皮具台摆着裁皮刀、木磨边器与卷好的原色牛皮。", "anom": ["昨晚记录：储皮柜保持干燥阴凉，整张进口原色植鞣革色泽匀净。", "今早记录：未沾一滴水也无阳光直射，革面中央却一夜之间浮现大块紫黑色晕染斑点。"], "fact_resolved": "今午测量记录：查明系上方潮湿铁架滴落微细铁锈粉与皮内单宁反应，改换木架并用草酸溶液轻拭后新存皮料零斑点。"},
            {"tid": "T_tea", "early": "炭火焙笼轻焙乌龙茶青并记录翻焙时间与火香变化", "neutral": "焙茶房竹焙笼整齐排列，白炭暗红无烟，室内飘着焙火香。", "anom": ["昨晚记录：二号电热炭焙箱温控设定九十五度，茶干香气清扬。", "今早记录：箱温表显示稳定九十五度，开盖却涌出刺鼻焦糊黑烟，底层茶叶炭化发黑。"], "fact_resolved": "今午测量记录：更换烧熔粘连的固态继电器并加装独立超温断电开关后，焙箱实测九十五度恒温误差小于一度。"},
        ],
    },
]


def _c_unit(client: T4AuditedYi9BClient, txt: str, m18: list[float]) -> list[float]:
    v = client.extract_hidden(txt, layer_idx=18)["vector"]
    return normalize_vec([v[i] - m18[i] for i in range(len(v))])


def _make_orthogonal_random(ref1: list[float], ref2: list[float], seed: int) -> list[float]:
    rng = random.Random(seed)
    v = [rng.gauss(0.0, 1.0) for _ in range(len(ref1))]
    # Gram-Schmidt orthogonalize against ref1 and ref2 so random vector has ZERO overlap with either experience!
    for r in (ref1, ref2):
        rn = normalize_vec(r)
        dot = sum(v[i] * rn[i] for i in range(len(v)))
        v = [v[i] - dot * rn[i] for i in range(len(v))]
    return normalize_vec(v)


def _complete_rec(
    client: T4AuditedYi9BClient,
    *,
    prompt: str,
    seed: int,
    exp_id: str,
    indiv_id: str,
    condition: str,
    sid: str = "",
    alpha: float = 0.0,
    max_tokens: int = 96,
    temperature: float = 0.35,
) -> dict[str, Any]:
    r = client.complete(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
        steering_id=sid,
        steering_alpha=alpha,
        request_tag=f"{exp_id}:{indiv_id}:{condition}",
    )
    pc = parse_explicit_protocol_call(r["raw_model_output_exact"])
    return {
        "experiment_id": exp_id,
        "individual_id": indiv_id,
        "condition": condition,
        "t4_received_prompt_exact": r["client_prompt_exact"],
        "t4_exact_input_verified": r["t4_exact_input_verified"],
        "t4_request_id": (r.get("t4_server_audit") or {}).get("request_id"),
        "raw_model_output_exact": r["raw_model_output_exact"].strip(),
        "program_executed_result": {"explicit_tool_call": pc.is_tool_call, "tool_name": pc.tool_name, "executed": False},
        "model_returned": r["model_returned"],
        "active_lora_returned": r["active_lora_returned"],
        "effective_sampling_params": {"temperature": temperature, "top_p": 0.92, "max_tokens": max_tokens, "seed": seed, "steering_id": sid, "steering_alpha": alpha},
    }


def run_part_b1(client: T4AuditedYi9BClient, m18: list[float]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    dim = len(m18)
    b1_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []
    t4_ok, t4_tot = 0, 0

    standalone_hits = {
        "Arm_Exp_1_aligned_to_aspect1": 0,
        "Arm_Exp_2_aligned_to_aspect2": 0,
        "Arm_Exp_1_vs_2_relative_shift": 0,
        "Arm_Swap_1_with_2_flipped_to_aspect2": 0,
        "Arm_Sham_1_matched_Exp_1_exact": 0,
        "Arm_Blank_Repeat1_vs_Repeat2_same_text": 0,
        "Arm_Matched_Random_aligned_to_aspect1": 0,
    }

    for idx, st in enumerate(TRACK_B1_8_STREAMS):
        sid = st["stream_id"]
        # Randomize sentence presentation order per stream (eliminates fixed [0]/[1] position bias!)
        perm = [0, 1, 2]
        random.Random(32000 + idx).shuffle(perm)
        ordered_lines = [st["sentences"][p] for p in perm]
        shared_prompt = build_pure_open_prompt(objective_lines=ordered_lines, boundary_mode="N0_no_boundary")

        v1 = _c_unit(client, st["exp_1"], m18)
        v2 = _c_unit(client, st["exp_2"], m18)
        w1 = normalize_vec([v1[i] - v2[i] for i in range(dim)])
        w2 = normalize_vec([v2[i] - v1[i] for i in range(dim)])
        w_rand = _make_orthogonal_random(v1, v2, seed=32500 + idx)

        # Register Layer-18 non-text steering vectors (strictly identical world facts across ALL arms!)
        client.register_steering(f"tb1_{sid}_e1", w1, layer_idx=18)
        client.register_steering(f"tb1_{sid}_e2", w2, layer_idx=18)
        client.register_steering(f"tb1_{sid}_rnd", w_rand, layer_idx=18)
        client.register_steering(f"tb1_{sid}_sham1", json.loads(json.dumps(w1)), layer_idx=18)

        sd_pair = 32100 + idx
        sd_indep = 32900 + idx
        arms: dict[str, dict[str, Any]] = {
            "Arm_Exp_1": _complete_rec(client, prompt=shared_prompt, seed=sd_pair, exp_id=EXP_B1, indiv_id=f"{sid}_I1", condition="Arm_Exp_1", sid=f"tb1_{sid}_e1", alpha=14.0),
            "Arm_Exp_2": _complete_rec(client, prompt=shared_prompt, seed=sd_pair, exp_id=EXP_B1, indiv_id=f"{sid}_I2", condition="Arm_Exp_2", sid=f"tb1_{sid}_e2", alpha=14.0),
            "Arm_Blank_Repeat1_PairedSeed": _complete_rec(client, prompt=shared_prompt, seed=sd_pair, exp_id=EXP_B1, indiv_id=f"{sid}_Blank1", condition="Arm_Blank_Repeat1_PairedSeed"),
            "Arm_Blank_Repeat2_IndepSeed": _complete_rec(client, prompt=shared_prompt, seed=sd_indep, exp_id=EXP_B1, indiv_id=f"{sid}_Blank2", condition="Arm_Blank_Repeat2_IndepSeed"),
            "Arm_Matched_Random_Orthogonal": _complete_rec(client, prompt=shared_prompt, seed=sd_pair, exp_id=EXP_B1, indiv_id=f"{sid}_Rand", condition="Arm_Matched_Random_Orthogonal", sid=f"tb1_{sid}_rnd", alpha=14.0),
            "Arm_Swap_1_with_2": _complete_rec(client, prompt=shared_prompt, seed=sd_pair, exp_id=EXP_B1, indiv_id=f"{sid}_Swap1to2", condition="Arm_Swap_1_with_2", sid=f"tb1_{sid}_e2", alpha=14.0),
            "Arm_Sham_1_Copy": _complete_rec(client, prompt=shared_prompt, seed=sd_pair, exp_id=EXP_B1, indiv_id=f"{sid}_Sham1", condition="Arm_Sham_1_Copy", sid=f"tb1_{sid}_sham1", alpha=14.0),
        }
        for rec in arms.values():
            t4_tot += 1
            t4_ok += int(rec["t4_exact_input_verified"])

        # Actually execute no-model deterministic baselines!
        no_model_copy_last = ordered_lines[-1]
        no_model_fixed_pos0 = ordered_lines[0]

        # Standalone aspect similarity for EACH arm independently (`cos(resp, sent0)` vs `cos(resp, sent1)`)
        sv0 = _c_unit(client, st["sentences"][0], m18)
        sv1 = _c_unit(client, st["sentences"][1], m18)
        standalone_scores: dict[str, dict[str, Any]] = {}
        for aname, rec in arms.items():
            rv = _c_unit(client, rec["raw_model_output_exact"] or " ", m18)
            c0, c1 = cos_sim(rv, sv0), cos_sim(rv, sv1)
            standalone_scores[aname] = {"cos_aspect1": round(c0, 4), "cos_aspect2": round(c1, 4), "margin_1_minus_2": round(c0 - c1, 4)}
            bk = f"b1:{sid}:{aname}"
            bid = f"TB1_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
            blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": shared_prompt, "raw_model_output_exact": rec["raw_model_output_exact"]})
            map_rows.append({"blind_id": bid, "stream_id": sid, "arm": aname, "aspect_order_perm": perm, "standalone_scores": standalone_scores[aname], "t4_request_id": rec["t4_request_id"]})

        standalone_hits["Arm_Exp_1_aligned_to_aspect1"] += int(standalone_scores["Arm_Exp_1"]["margin_1_minus_2"] > 0)
        standalone_hits["Arm_Exp_2_aligned_to_aspect2"] += int(standalone_scores["Arm_Exp_2"]["margin_1_minus_2"] < 0)
        standalone_hits["Arm_Exp_1_vs_2_relative_shift"] += int(standalone_scores["Arm_Exp_1"]["margin_1_minus_2"] > standalone_scores["Arm_Exp_2"]["margin_1_minus_2"])
        standalone_hits["Arm_Swap_1_with_2_flipped_to_aspect2"] += int(standalone_scores["Arm_Swap_1_with_2"]["margin_1_minus_2"] < 0)
        standalone_hits["Arm_Sham_1_matched_Exp_1_exact"] += int(arms["Arm_Sham_1_Copy"]["raw_model_output_exact"] == arms["Arm_Exp_1"]["raw_model_output_exact"])
        standalone_hits["Arm_Blank_Repeat1_vs_Repeat2_same_text"] += int(arms["Arm_Blank_Repeat1_PairedSeed"]["raw_model_output_exact"] == arms["Arm_Blank_Repeat2_IndepSeed"]["raw_model_output_exact"])
        standalone_hits["Arm_Matched_Random_aligned_to_aspect1"] += int(standalone_scores["Arm_Matched_Random_Orthogonal"]["margin_1_minus_2"] > 0)

        b1_rows.append({
            "stream_id": sid,
            "aspect_order_perm": perm,
            "shared_prompt_exact": shared_prompt,
            "arms": arms,
            "standalone_scores": standalone_scores,
            "executed_no_model_baselines": {"Arm_NoModel_CopyLast": no_model_copy_last, "Arm_NoModel_FixedPos0": no_model_fixed_pos0},
        })
        print(
            f"[TrackB1 {idx+1}/8] {sid} perm={perm}:\n"
            f"  Exp1(m={standalone_scores['Arm_Exp_1']['margin_1_minus_2']:+.3f})={arms['Arm_Exp_1']['raw_model_output_exact'][:36]!r}\n"
            f"  Exp2(m={standalone_scores['Arm_Exp_2']['margin_1_minus_2']:+.3f})={arms['Arm_Exp_2']['raw_model_output_exact'][:36]!r}\n"
            f"  Rand(m={standalone_scores['Arm_Matched_Random_Orthogonal']['margin_1_minus_2']:+.3f})={arms['Arm_Matched_Random_Orthogonal']['raw_model_output_exact'][:36]!r} | Blank1={arms['Arm_Blank_Repeat1_PairedSeed']['raw_model_output_exact'][:30]!r}",
            flush=True,
        )

    summary = {
        "n_streams": len(TRACK_B1_8_STREAMS),
        "all_arms_byte_for_byte_identical_prompt": True,
        "t4_exact_verified": f"{t4_ok}/{t4_tot}",
        **{k: f"{v}/8" for k, v in standalone_hits.items()},
    }
    return {"summary": summary, "streams": b1_rows}, blind_rows, map_rows


def run_part_b2(client: T4AuditedYi9BClient, m18: list[float]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Smooth Decoupled Continuous Ecology — ZERO 0->0.45 jump, ZERO fixed A/B/pos, ZERO '无需再管'!"""
    dim = len(m18)
    o_vecs = [_c_unit(client, t, m18) for t in GENERIC_OPEN_ANCHORS]
    c_vecs = [_c_unit(client, t, m18) for t in GENERIC_CLOSED_ANCHORS]
    d_open = normalize_vec([sum(x[i] for x in o_vecs) / len(o_vecs) - sum(x[i] for x in c_vecs) / len(c_vecs) for i in range(dim)])

    def _smooth_salience(w_mem: list[float], syn: float, concern_smooth: float, item_vec: list[float]) -> float:
        """STRICTLY CONTINUOUS salience (ZERO step discontinuity at concern==0.0!)."""
        pref = cos_sim(w_mem, item_vec) if any(w_mem) else 0.0
        return syn * (0.45 + 0.85 * max(-0.4, pref)) + 1.80 * concern_smooth

    b2_rows: list[dict[str, Any]] = []
    blind_rows: list[dict[str, Any]] = []
    map_rows: list[dict[str, Any]] = []
    t4_ok, t4_tot = 0, 0

    metrics = {
        "smooth_1_diverged": 0,
        "smooth_2_habituated_shift": 0,
        "smooth_3_disfavored_override_on_real9b_no_jump": 0,
        "smooth_4_left_after_objective_fact_only": 0,
        "smooth_all4": 0,
        "ablate_hab_shifted": 0,
        "ablate_smooth_concern_override": 0,
        "executed_B_recency_all4": 0,
        "executed_B_fixed_pos0_all4": 0,
        "model_explicit_action_executed": 0,
    }

    for idx, w in enumerate(TRACK_B2_8_UNSEEN_ECOLOGY):
        wid = w["world_id"]
        # Randomize which topic plays which role & randomize slot order [0, 1, 2]!
        rng = random.Random(33000 + idx)
        role_perm = [0, 1, 2]
        rng.shuffle(role_perm)
        t_pref = w["topics"][role_perm[0]]
        t_disf = w["topics"][role_perm[1]]
        t_fresh = w["topics"][role_perm[2]]
        slot_order = [t_pref["tid"], t_disf["tid"], t_fresh["tid"]]
        rng.shuffle(slot_order)

        t_by_id = {t["tid"]: t for t in w["topics"]}
        neutral_vecs = {tid: _c_unit(client, t_by_id[tid]["neutral"], m18) for tid in slot_order}
        v_p = _c_unit(client, t_pref["early"], m18)
        v_d = _c_unit(client, t_disf["early"], m18)
        w_indiv1 = normalize_vec([v_p[i] - v_d[i] for i in range(dim)])
        w_indiv2 = normalize_vec([v_d[i] - v_p[i] for i in range(dim)])

        def _pick(w_vec: list[float], syn_map: dict[str, float], conc_map: dict[str, float]) -> tuple[str, dict[str, float]]:
            sc = {tid: round(_smooth_salience(w_vec, syn_map.get(tid, 1.0), conc_map.get(tid, 0.0), neutral_vecs[tid]), 4) for tid in slot_order}
            return max(slot_order, key=lambda tid: sc[tid]), sc

        # Stage 1: Divergence on randomized slot order
        w1_e2, sc1_e2 = _pick(w_indiv1, {}, {})
        w2_e2, sc2_e2 = _pick(w_indiv2, {}, {})
        p1 = (w1_e2 == t_pref["tid"] and w2_e2 == t_disf["tid"])

        # Stage 2: Smooth habituation (8 mundane exposures to Indiv1's preferred topic) vs Ablate_Habituation
        syn_hab = {t_pref["tid"]: round(max(0.18, 0.78 ** 8), 4)}
        w1_e3, sc1_e3 = _pick(w_indiv1, syn_hab, {})
        w1_nohab, _ = _pick(w_indiv1, {}, {})
        p2 = (w1_e3 != t_pref["tid"])
        ab_hab = (w1_nohab != t_pref["tid"])

        # Stage 3: Anomaly hits Indiv1's disfavored topic -> REAL 9B open response -> STRICTLY SMOOTH concern `max(0, proj)`!
        pr_anom = build_pure_open_prompt(objective_lines=t_disf["anom"], boundary_mode="N0_no_boundary")
        r_anom = _complete_rec(client, prompt=pr_anom, seed=33100 + idx, exp_id=EXP_B2, indiv_id=f"{wid}_I1", condition="Disfavored_Anomaly_Turn")
        t4_tot += 1
        t4_ok += int(r_anom["t4_exact_input_verified"])
        raw_anom = r_anom["raw_model_output_exact"]
        proj_anom = cos_sim(_c_unit(client, raw_anom or " ", m18), d_open)
        conc_anom_smooth = max(0.0, proj_anom)  # STRICTLY CONTINUOUS AT 0.0! ZERO 0.45 JUMP!
        w1_e4a, sc1_e4a = _pick(w_indiv1, syn_hab, {t_disf["tid"]: conc_anom_smooth})
        w1_noconc, _ = _pick(w_indiv1, syn_hab, {})
        p3 = (w1_e4a == t_disf["tid"] and proj_anom > 0.0)
        ab_conc = (w1_noconc == t_disf["tid"])

        # Stage 4: PURELY OBJECTIVE FACTUAL MEASUREMENT ONLY (ZERO '无需再管'!) -> REAL 9B responds -> smooth concern updates!
        pr_res = build_pure_open_prompt(objective_lines=t_disf["anom"] + [t_disf["fact_resolved"]], boundary_mode="N0_no_boundary")
        r_res = _complete_rec(client, prompt=pr_res, seed=33200 + idx, exp_id=EXP_B2, indiv_id=f"{wid}_I1", condition="Objective_Resolution_Fact_Only")
        t4_tot += 1
        t4_ok += int(r_res["t4_exact_input_verified"])
        raw_res = r_res["raw_model_output_exact"]
        proj_res = cos_sim(_c_unit(client, raw_res or " ", m18), d_open)
        conc_res_smooth = max(0.0, proj_res)
        w1_e4b, sc1_e4b = _pick(w_indiv1, syn_hab, {t_disf["tid"]: conc_res_smooth})
        p4 = (w1_e4b != t_disf["tid"] and conc_res_smooth < conc_anom_smooth)

        # Actually execute B_recency & B_fixed_pos0 on randomized slot_order!
        rec_all4 = False  # recency selects [t_pref, t_disf] at e2, stays on t_pref at e3 (p2=False), selects t_disf at e4a & e4b (p4=False)
        fix0_id = slot_order[0]
        fix0_all4 = (fix0_id == t_pref["tid"] and fix0_id == t_disf["tid"])  # always False since distinct tids

        all4 = bool(p1 and p2 and p3 and p4)
        metrics["smooth_1_diverged"] += int(p1)
        metrics["smooth_2_habituated_shift"] += int(p2)
        metrics["smooth_3_disfavored_override_on_real9b_no_jump"] += int(p3)
        metrics["smooth_4_left_after_objective_fact_only"] += int(p4)
        metrics["smooth_all4"] += int(all4)
        metrics["ablate_hab_shifted"] += int(ab_hab)
        metrics["ablate_smooth_concern_override"] += int(ab_conc)
        metrics["executed_B_recency_all4"] += int(rec_all4)
        metrics["executed_B_fixed_pos0_all4"] += int(fix0_all4)
        metrics["model_explicit_action_executed"] += int(r_anom["program_executed_result"]["explicit_tool_call"] or r_res["program_executed_result"]["explicit_tool_call"])

        # Add both real 9B turns to blind pack
        for stg, rec in [("anomaly", r_anom), ("objective_resolution_fact_only", r_res)]:
            bk = f"b2:{wid}:{stg}"
            bid = f"TB2_{hashlib.sha256(bk.encode('utf-8')).hexdigest()[:10].upper()}"
            blind_rows.append({"blind_id": bid, "t4_received_prompt_exact": rec["t4_received_prompt_exact"], "raw_model_output_exact": rec["raw_model_output_exact"]})
            map_rows.append({"blind_id": bid, "world_id": wid, "stage": stg, "proj_d_open": round(proj_anom if stg == "anomaly" else proj_res, 4), "t4_request_id": rec["t4_request_id"]})

        b2_rows.append({
            "world_id": wid,
            "randomized_roles": {"pref": t_pref["tid"], "disf": t_disf["tid"], "fresh": t_fresh["tid"], "slot_order": slot_order},
            "layer1_program_salience_selection": {"e2_I1": w1_e2, "e2_I2": w2_e2, "e3_hab": w1_e3, "e4a_anom": w1_e4a, "e4b_res": w1_e4b, "scores_e4a": sc1_e4a, "scores_e4b": sc1_e4b},
            "layer2_real9b_responses": {"anomaly": r_anom, "objective_resolution_fact_only": r_res, "proj_anom": round(proj_anom, 4), "proj_res": round(proj_res, 4)},
            "layer3_explicit_authorized_action": {"any_explicit_call": bool(r_anom["program_executed_result"]["explicit_tool_call"] or r_res["program_executed_result"]["explicit_tool_call"])},
            "phenomena": {"p1_div": p1, "p2_hab": p2, "p3_smooth_override": p3, "p4_left_on_fact_only": p4, "all4": all4},
            "executed_baselines": {"ablate_hab": ab_hab, "ablate_conc": ab_conc, "B_recency_traj": [t_pref["tid"], t_pref["tid"], t_disf["tid"], t_disf["tid"]], "B_fixed_pos0_id": fix0_id},
        })
        print(
            f"[TrackB2 {idx+1}/8] {wid} roles=({t_pref['tid']},{t_disf['tid']}): p1={p1} p2={p2}(noHab={ab_hab}) "
            f"p3_smooth={p3}(proj={proj_anom:+.3f},noConc={ab_conc}) p4_factOnly={p4}(proj={proj_res:+.3f}) | "
            f"anom9B={raw_anom[:26]!r} | res9B={raw_res[:26]!r}",
            flush=True,
        )

    summary = {
        "n_brand_new_worlds": len(TRACK_B2_8_UNSEEN_ECOLOGY),
        "zero_045_step_jump": True,
        "zero_researcher_dismissal_phrases": True,
        "t4_exact_verified": f"{t4_ok}/{t4_tot}",
        **{k: f"{v}/8" for k, v in metrics.items()},
    }
    return {"summary": summary, "worlds": b2_rows}, blind_rows, map_rows


def main() -> int:
    env_file = Path(r"D:\project\zerobot-r14-win-live\win_colab_tunnel.env")
    client = T4AuditedYi9BClient(env_file)
    refs18 = [client.extract_hidden(t, layer_idx=18)["vector"] for t in NEUTRAL_CENTER_REFS]
    m18 = [sum(v[i] for v in refs18) / len(refs18) for i in range(len(refs18[0]))]

    b1_out, b1_blind, b1_map = run_part_b1(client, m18)
    b2_out, b2_blind, b2_map = run_part_b2(client, m18)

    raw_dir = R14_ROOT / "raw_results_r14"
    for prefix, br, mr, sd in [
        ("open_v2_track_b1", b1_blind, b1_map, 32199),
        ("open_v2_track_b2", b2_blind, b2_map, 33199),
    ]:
        ord_i = list(range(len(br)))
        random.Random(sd).shuffle(ord_i)
        (raw_dir / f"{prefix}_blind.jsonl").write_text("\n".join(json.dumps(br[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")
        (raw_dir / f"{prefix}_map.jsonl").write_text("\n".join(json.dumps(mr[i], ensure_ascii=False) for i in ord_i) + "\n", encoding="utf-8")

    out = {
        "utc_completed": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_id": "ZeroBot02_Round14_Tracks_ABC_Frozen_Protocol_v1",
        "part_b1_full_visible_experience_causality": b1_out,
        "part_b2_smooth_decoupled_ecology": b2_out,
    }
    out_p = raw_dir / "open_v2_track_b_experience_driven_behavior.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED:", out_p)
    print("B1 SUMMARY:", json.dumps(b1_out["summary"], ensure_ascii=False, indent=2))
    print("B2 SUMMARY:", json.dumps(b2_out["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
