from decimal import Decimal as D
from unittest import TestCase, main

import duration as m


class Duration(TestCase):
    def test_slope_includes_intercept(self):
        self.assertEqual(m.slope([(n, D("0.12")*n+91) for n in (100,200,300)]),D("0.12"))
        with self.assertRaises(ValueError):
            m.slope([(1,D(1)),(1,D(2))])

    def test_scalar_tail_and_pairs(self):
        for n in (4,64,240,241,242,243,1024):
            linear, extra = m.projection(D(160),D(128),D(1),n)
            self.assertEqual(linear,10*(n//4)+2*(n%4))
            self.assertEqual(extra,D(n)*(n-64)/2)
            self.assertEqual(m.visits(n),sum(range(1,n+1)))
        self.assertEqual(m.projection(D(160),D(128),D(1),241),(D(602),D("21328.5")))

    def test_shared_cost_cancels(self):
        fit, rows = m.forecast()
        self.assertEqual(len(fit),12)
        self.assertEqual([x["pairs"] for x in fit],[100,164,228,292,356,420]*2)
        for b,e in ((rows[0],rows[1]),(rows[2],rows[3])):
            self.assertEqual(b["additional_s"],e["additional_s"])
            gap = (D(b["body64_s"])-D(e["body64_s"]))*60/16
            self.assertLessEqual(abs(D(b["predicted_s"])-D(e["predicted_s"])-gap),D(".000001"))


if __name__=="__main__":
    main()
