"""Exercise both shell grouping and passive reception locally, without the UART device."""
from pathlib import Path
import os
from shlex import quote
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase,main
import quiet

REMOTE = "/tmp/a7bench.AbC123"
TAG = "aa0123456789"


class QuietTest(TestCase):
    def test_shell(self):
        for label,driver in quiet.DRIVERS.items():
            for rc in (0,7):
                with self.subTest(label=label,rc=rc), TemporaryDirectory() as d:
                    path = Path(d)
                    script, args = driver.split(" ",1)
                    (path/script).write_text('test -d .running || exit 2\necho "$*"\necho diag >&2\nexit '+str(rc)+'\n')
                    guard,start = (s.replace(REMOTE,quote(d)) for s in quiet.commands(REMOTE,label,TAG))
                    dry = lambda cmd: subprocess.run(["sh","-c",cmd],capture_output=True,text=True,timeout=5)
                    self.assertEqual(dry(guard).returncode,0)
                    self.assertNotEqual(dry(guard).returncode,0)
                    reply = dry(start)
                    self.assertRegex(reply.stdout,rf"pid=[1-9][0-9]*\n\nA7_DONE{TAG}={rc}\n")
                    self.assertEqual((path/(label+".console")).read_text(),args+"\ndiag\n")
                    self.assertEqual((path/(label+".rc")).read_text(),str(rc)+"\n")
                    self.assertFalse((path/".running").exists())
                    self.assertNotEqual(dry(guard).returncode,0)

    def test_receive(self):
        r,w = os.pipe()
        with os.fdopen(r,"rb",buffering=0) as stream,os.fdopen(w,"wb",buffering=0) as sender:
            sender.write(b"\nA7_DONE123456789012=0\r\n")
            with self.assertRaises(TimeoutError):
                quiet.receive(stream,TAG,0.02)
            sender.write(b"!"*250+b"\r\nA7_DONE"+TAG.encode()+b"=17\r\n")
            self.assertEqual(quiet.receive(stream,TAG,2),17)
            sender.close()
            with self.assertRaises(EOFError):
                quiet.receive(stream,TAG,2)

    def test_guard(self):
        with self.assertRaises(ValueError):
            quiet.commands(REMOTE+";date","longer",TAG)
        with self.assertRaises(KeyError):
            quiet.commands(REMOTE,"unknown",TAG)
        with self.assertRaises(ValueError):
            quiet.commands(REMOTE,"longer","x;date")


if __name__=="__main__":
    main()
