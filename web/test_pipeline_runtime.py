"""Windows process encoding regressions; no model calls or research artifacts.

Run: python -m unittest web.test_pipeline_runtime
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from web import app


class PipelineRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.task_id = 'runtime_encoding_test'
        app.TASKS[self.task_id] = {'status': 'running', 'log': []}
        self.addCleanup(app.TASKS.pop, self.task_id, None)

    def run_child(self, source):
        popen = subprocess.Popen

        def start(_cmd, **kwargs):
            return popen([sys.executable, '-u', '-c', source], **kwargs)

        with patch.dict(os.environ, {'PYTHONUTF8': '0', 'PYTHONIOENCODING': 'gbk'}):
            with patch.object(app.subprocess, 'Popen', side_effect=start):
                app.run_pipeline(self.task_id, 'plan', '测试', '', 1, Path('unused'))
        return app.TASKS[self.task_id]

    def test_nested_chinese_process_output(self):
        result = self.run_child(
            "import subprocess,sys; "
            "r=subprocess.run([sys.executable,'-c',\"print('嵌套中文日志 ✓')\"],"
            "capture_output=True,text=True,check=True);print(r.stdout,end='')"
        )
        self.assertEqual(result['returncode'], 0)
        self.assertEqual(result['status'], 'done')
        self.assertEqual(result['log'], ['嵌套中文日志 ✓'])

    def test_foreign_bytes_are_visible_and_do_not_abort_process(self):
        result = self.run_child(
            "import sys;sys.stdout.buffer.write(b'foreign:\\xa1\\n');"
            "sys.stdout.flush();print('继续完成')"
        )
        self.assertEqual(result['returncode'], 0)
        self.assertEqual(result['status'], 'done')
        self.assertIn('继续完成', result['log'])
        self.assertTrue(any('[server] 警告' in line for line in result['log']))

    def test_reader_failure_does_not_leave_child_running(self):
        class BrokenStream:
            def __iter__(self):
                raise OSError('test stream disconnected')

            def close(self):
                pass

        class Child:
            stdout = BrokenStream()
            returncode = None

            def poll(self):
                return self.returncode

            def terminate(self):
                self.returncode = -15

            def wait(self, timeout=None):
                return self.returncode

        child = Child()
        with patch.object(app.subprocess, 'Popen', return_value=child):
            app.run_pipeline(self.task_id, 'plan', '测试', '', 1, Path('unused'))
        result = app.TASKS[self.task_id]
        self.assertEqual(child.poll(), -15)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['returncode'], -15)
        self.assertIn('test stream disconnected', result['error'])


if __name__ == '__main__':
    unittest.main()
