"""Protect the measurement decision from corrupted or partially cached adversarial records."""
import unittest
import hardware as hw
import verify as v
import json


class Storage(unittest.TestCase):
    def test_window(self):
        log=(v.DATA/"raw/validation/qemu.txt").read_text()
        v.inspect(log,False)
        for before,after in (("rows=66560","rows=66561"),("design=stock","design=direct"),
                             ("payload=33546240","payload=33546241"),("bad_rows=0","bad_rows=1"),
                             ("calls=64","calls=65"),("read_s=","read_s=-")):
            with self.subTest(before=before):
                self.assertIn(before,log)
                with self.assertRaises(ValueError):
                    v.inspect(log.replace(before,after,1),False)

    def test_geometry(self):
        record=json.loads((v.DATA/"raw/design.txt").read_text())
        hw.check(record)
        self.assertEqual(2*((3+1)//2),record["design"]["period"])
        self.assertEqual(2048,record["design"]["ddr_row_bytes"])
        self.assertEqual(9375000,record["design"]["raw_bytes_per_s"])
        record["design"]["raw_bytes_per_s"]=12500000
        with self.assertRaises(ValueError):
            hw.check(record)

    def test_sd_data_phase(self):
        evidence=(v.DATA/"raw/rtl.txt").read_text()
        self.assertEqual(v.phy.check_files(),v.phy.replay(evidence))
        for original,altered in [("cycles_to_hold=4724","cycles_to_hold=-1"),
                                 ("max_period=5 ","max_period=4 "),
                                 ("crc_error=1","crc_error=0"),("accepts=128","accepts=127"),
                                 ("words=16384","words=16383"),("rx_peak=64","rx_peak=63")]:
            with self.subTest(field=original):
                self.assertIn(original,evidence)
                with self.assertRaises(ValueError):
                    v.phy.replay(evidence.replace(original,altered,1))
        a,words=v.phy.stimulus(4,0)
        b,same=v.phy.stimulus(4,1)
        self.assertEqual(words,same)
        self.assertEqual([i for i,(x,y) in enumerate(zip(a.split(),b.split(),strict=True)) if x!=y],
                         [8+1+1024+5])

    def test_waveform(self):
        text=(v.DATA/"raw/pressure.csv").read_text()
        self.assertEqual(v.phy.trace_check(text),(77,4283,4794,4801,8269,8271))
        with self.assertRaises(ValueError):
            v.phy.trace_check(text.replace("4801,64,512,1,", "4801,64,512,0,",1))
        with self.assertRaises(ValueError):
            v.phy.trace_check(text.replace("8269,64,512,1,1,1,", "8269,64,512,1,1,0,",1))

    def test_no_single_favorable_leg(self):
        def case(pass_id, design, wall, cpu):
            return dict(turn=str(pass_id),design=design,read_s=wall,cpu_s=cpu,
                        extra_bytes=0,mmc_written="0",advice_errors="0")
        legs=[case(i,"stock",10,4) for i in (1,2)]
        legs.append(case(1,"direct",8,2))
        self.assertEqual(v.select(legs),"stock")
        for attr,value in (("read_s",11),("cpu_s",5),("mmc_written","1"),
                           ("advice_errors","1"),("extra_bytes",-512)):
            row=case(2,"direct",8,2)
            self.assertEqual(v.select(legs+[row]),"direct")
            row[attr]=value
            self.assertEqual(v.select(legs+[row]),"stock")
        legs.append(case(2,"direct",8,2))
        legs.extend(case(i,"aligned",7,3) for i in (1,2))
        self.assertEqual(v.select(legs),"direct")

    def test_archived_recovery_denominators(self):
        import slot_recovery
        import csv
        from io import StringIO
        rows=list(csv.DictReader(StringIO(slot_recovery.summary())))
        def count(key,limit):
            return sum(int(t[key]) for t in rows if t["source"].startswith("slot-") and
                       int(t["start_lt_bytes"])==limit)
        self.assertEqual(count("rows_checked",16384),5574621)
        self.assertEqual(count("rows_checked",524288),153640024)
        self.assertEqual(count("rows_recovered",16384),389)
        self.assertEqual(count("rows_recovered",524288),613)

    def test_sector_ceiling(self):
        self.assertEqual(66560*504,v.PAYLOAD)
        self.assertEqual((v.PAYLOAD+65535)//65536,512)
        self.assertEqual(66560//1024*((1024*504+65535)//65536),520)
        self.assertEqual(1024*504,126*4096)


if __name__=="__main__":
    unittest.main()
