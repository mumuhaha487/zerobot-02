"""Render the locked comparison table from result JSON, retaining missing observations."""

from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
W, H = 1380, 818
ORDER = (
    ("4b_lora_dual","4B LoRA + 双系统"),
    ("4b_lora_model_free","4B LoRA + 无模型身体"),
    ("4b_lora_stateless","4B LoRA + 无身体 LM"),
    ("4b_matched_off_dual","4B 同卡关闭 LoRA + 双系统"),
    ("4b_native_dual","4B 原生 + 双系统"),
    ("8b_native_dual","8B 原生 P0 + 双系统"),
    ("8b_think_cal_dual","8B 思考校准 + 双系统"),
    ("bow_dual","词袋 + 双系统"), ("oracle_dual","Oracle + 双系统"))


def render():
    src = OUT/"results.json"
    measured = src.is_file()
    src = src if measured else OUT/"references.json"
    data = json.loads(src.read_bytes())
    arms = data["arms" if measured else "historical"]
    pairs = data["paid_twin_pairs_of_96"]
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(W), height=str(H),
                      viewBox=f"0 0 {W} {H}", role="img", attrib={"aria-labelledby":"title desc"})
    ET.SubElement(root,"title",id="title").text = "4B 感知 LoRA 与 R5B 锁定身体：24 个世界的结果"
    ET.SubElement(root,"desc",id="desc").text = (
        "比较同词袋反义线索、隐藏和免费首问、隐藏生存、两种反转和严格15浮点移植。"
        "按组显示数值，条长以各列固定分母归一化。未测结果显示待测，不作零分。")
    ET.SubElement(root,"metadata").text = json.dumps(
        {"source":src.name, "sha256":sha256(src.read_bytes()).hexdigest(),"has_8b1_results":measured})
    canvas = ET.SubElement(root,"g",attrib={"font-family":"Microsoft YaHei, Noto Sans CJK SC, sans-serif"})

    def box(x,y,width,height,fill):
        ET.SubElement(canvas,"rect",x=str(x),y=str(y),width=str(width),height=str(height),fill=fill)

    def txt(x,y,s,size=16,color="#172e35",bold=False,center=False):
        el = ET.SubElement(canvas,"text",x=str(x),y=str(y),fill=color,attrib={
            "font-size":str(size),"font-weight":"650" if bold else "400",
            "text-anchor":"middle" if center else "start"})
        el.text = s

    box(0,0,W,H,"#ffffff")
    txt(36,41,"ROUND 8B · 01",16,"#23605c",True)
    txt(36,84,"感知读准以后，同一具身体表现如何？",34,bold=True)
    txt(36,117, "24 个配对世界。首问率是每个评估窗口首节点的平均追问概率；HVS 是存活健康时刻比例。",17)
    starts = [310,458,580,702,854,976,1128,1250]
    widths = [116,100,100,100,100,100,100,100]
    centers = [x+w/2 for x,w in zip(starts,widths,strict=True)]
    colors = ["#85712f", "#287a72","#287a72","#287a72", "#23639a","#23639a","#8a5471","#8a5471"]
    for left,right,label,c in ((310,426,"感知","#85712f"),(458,802,"U1 · 信息与生存","#287a72"),
                               (854,1076,"U2 · 反转","#23639a"),(1128,1350,"15 浮点 · 换心","#8a5471")):
        txt((left+right)/2,160,label,17,c,True,True)
        box(left,170,right-left,2,c)
    txt(36,203,"感知器 + 身体",17,bold=True)
    for x,label in zip(centers,("付费整对","隐藏首问","免费首问","隐藏 HVS",
                                "发育确认","冷醒留出","完整句","纯夸赞"),strict=True):
        txt(x,203,label,16,bold=True,center=True)
    box(32,217,W-64,1,"#bdcccd")
    keys = ["pairs","hidden_probe","free_probe","hidden_hvs","u2_reversal_confirmed_developmental",
            "cold_heldout_dual_reversal","full_bilateral_15","appraisal_bilateral_15"]
    for i,(k,label) in enumerate(ORDER):
        y = 222+i*48
        if i==0:
            box(32,y,W-64,46,"#eaf4f2")
            box(32,y,4,46,"#287a72")
        elif i==4:
            box(32,y-2,W-64,1,"#bdcccd")
        txt(46,y+28,label,17,bold=i==0)
        a = arms.get(k)
        for col,(name,x,w) in enumerate(zip(keys,starts,widths,strict=True)):
            is_lora = k.startswith("4b_lora")
            if col == 0:
                is_body_only = k in ("bow_dual","4b_lora_stateless")
                val = None if is_body_only else pairs.get("4b_lora_dual" if is_lora else k)
                denom = 96
            else:
                is_body_only = False
                val = a.get(name) if a else None
                denom = 1 if col in (1,2,3) else 24
            if val is None:
                note = "不适用" if is_body_only else "待测"
                txt(x+w/2,y+25,note,15,"#636f70",center=True)
                continue
            if not 0 <= val <= denom:
                raise ValueError(f"out of range: {k}/{name}")
            msg = f"{val*100:.1f}%" if denom==1 else f"{val}/{denom}"
            txt(x+w/2,y+23,msg,17,bold=i==0,center=True)
            box(x+4,y+32,w-8,3,"#e2e9e9")
            if val:
                box(x+4,y+32,(w-8)*val/denom,3,colors[col])
    box(32,663,W-64,1,"#bdcccd")
    txt(36,695,"发育确认：按原锁，B 期连续达到两方向阈值的世界数。冷醒留出：A、B 期冷醒后，四个偏好方向均正确（概率 > 0.5）。",16)
    txt(36,725,"换心：双方供体各有且仅有 15 个慢权，交换后两位受体都改变偏好才计 1 块。纯夸赞按 24 个世界计，使用 12 条不同短句。",16)
    txt(36,755,"付费整对：每对的两条反义线索都读对。无模型身体复用同一 LoRA 读数；无身体 LM 直接选动作；词袋为特征向量，无五分类头。",16)
    txt(36,791,"数据："+("本轮 4B LoRA 开/关实测、R5B 与 R6A 锁定基线。" if measured else
        "R5B 与 R6A 锁定基线。本轮四行待推理与闭环完成。"),15,"#365755")
    ET.ElementTree(root).write(OUT/"u1_u2_surgery.svg",encoding="utf-8",xml_declaration=True)


if __name__ == "__main__":
    render()
