"""Deadline gate checks on the real CPU receiver current buffer; no GPU needed."""

import unittest
from unittest.mock import patch

import numpy as np
import coexist as c


class GateTest(unittest.TestCase):
    def setUp(self):
        self.body=c.CPUBody(5)
        self.body.current[:]=np.arange(self.body.pop,dtype="f4")*.01
        self.old=self.body.current.copy()
        self.j={"deadline_ns":100,"current":[-.5,-.25,.25,.5],"version":0}

    def test_expired_on_arrival(self):
        with patch.object(c,"clock",return_value=100):
            self.assertEqual(c.deliver(self.body,False,self.j,1),("expired",None))
        np.testing.assert_array_equal(self.body.current,self.old)
        self.assertNotIn("commit_ns",self.j)

    def test_copy_crossed_deadline(self):
        with patch.object(c,"clock",side_effect=[99,101]):
            self.assertEqual(c.deliver(self.body,False,self.j,1),("rollback_late",None))
        np.testing.assert_array_equal(self.body.current,self.old)
        self.assertNotIn("commit_ns",self.j)

    def test_delivered_to_four_groups_only(self):
        twin=c.CPUBody(5)
        twin.current[:]=self.old
        with patch.object(c,"clock",side_effect=[60,80]):
            self.assertEqual(c.deliver(self.body,False,self.j,1),("accepted",None))
        np.testing.assert_array_equal(self.body.current[:64],self.old[:64]+np.repeat(np.array(self.j["current"],"f4"),16))
        np.testing.assert_array_equal(self.body.current[64:],self.old[64:])
        self.body.tick(1)
        twin.tick(1)
        self.assertGreater(float(np.max(np.abs(self.body.v[:64]-twin.v[:64]))),.1)
        np.testing.assert_array_equal(self.body.v[64:],twin.v[64:])
        self.assertEqual(self.j["commit_ns"],80)


if __name__=="__main__":
    unittest.main()
