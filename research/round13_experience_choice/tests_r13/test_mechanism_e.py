"""Unit tests for Mechanism E (Phrase-Cooccurrence Outcome-Signed Attention)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

R13_ROOT = Path(__file__).resolve().parents[1]
if str(R13_ROOT) not in sys.path:
    sys.path.insert(0, str(R13_ROOT))

from core_r13.mechanism_e import MechanismEPhraseAttention, rank_with_mechanism_E
from core_r13.selection_mechanisms import compute_corpus_idf


class TestMechanismE(unittest.TestCase):
    def test_self_echo_guard_and_outcome_phrase_polarity(self) -> None:
        pool = [
            {"mem_id": 1, "ts": 1.0, "source": "a", "content": "陶瓷杯倒沸水隔热稳当顺手。"},
            {"mem_id": 2, "ts": 2.0, "source": "b", "content": "陶瓷杯杯口裂纹渗水烫手不宜装开水。"},
            {"mem_id": 3, "ts": 3.0, "source": "c", "content": "玻璃壶出水利落防烫稳当。"},
            {"mem_id": 4, "ts": 4.0, "source": "d", "content": "玻璃壶壶嘴渗水握柄烫手。"},
        ]
        idf = compute_corpus_idf([c["content"] for c in pool])
        st = MechanismEPhraseAttention()
        st.record_passive_exposure("桌上有陶瓷杯和玻璃壶。")
        st.record_passive_exposure("系统自语重复测试", is_self_output=True)
        self.assertNotIn("自语", st.passive_tokens)
        st.record_active_choice("选用陶瓷杯倒沸水隔热稳当顺手")
        st.record_realized_outcome("陶瓷杯倒沸水隔热稳当顺手", realized_delta=0.8, idf=idf)
        st.record_realized_outcome("杯口裂纹渗水烫手", realized_delta=-0.8, idf=idf)

        res = rank_with_mechanism_E(pool, query_text="刚烧开一壶滚烫白开水", state=st, top_k=2)
        self.assertEqual(res["selected_ids"][0], 1)
        # Sham copy must give identical ranking
        st_sham = MechanismEPhraseAttention.from_dict(st.to_dict())
        res_sham = rank_with_mechanism_E(pool, query_text="刚烧开一壶滚烫白开水", state=st_sham, top_k=2)
        self.assertEqual(res["selected_ids"], res_sham["selected_ids"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
