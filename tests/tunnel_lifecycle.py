"""Offline regression for connector selection, pure helpers, without starting real services."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'skill' / 'scripts'))
import boot_g4 as boot  # noqa: E402


class TunnelLifecycleTest(unittest.TestCase):
    def test_ssh_reconnect_only_reads_current_attempt(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(boot, 'LOG_DIR', Path(directory)), \
                patch.object(boot, '_tunnel_alive', return_value=True), \
                patch.object(boot.time, 'sleep'):
            log = Path(directory) / 'ssh_tunnel.log'
            log.write_text('Permission denied\n[ssh-tunnel] connecting forward@host\n')
            with patch.object(boot.time, 'time', side_effect=range(8)):
                boot.wait_for_tunnel_ready('ssh', timeout_sec=5)
            with log.open('a') as fh:
                fh.write('remote port forwarding failed for listen port 18095\n')
            with patch.object(boot.time, 'time', side_effect=range(8)), \
                    self.assertRaisesRegex(SystemExit, 'remote port forwarding failed'):
                boot.wait_for_tunnel_ready('ssh', timeout_sec=5)

    def test_ssh_banner_exceeding_eight_lines_preserves_error(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(boot, 'LOG_DIR', Path(directory)), \
                patch.object(boot, '_tunnel_alive', return_value=True), \
                patch.object(boot.time, 'sleep'):
            log = Path(directory) / 'ssh_tunnel.log'
            banner = ''.join(f'warning line {i}\n' for i in range(12))
            log.write_text(banner + '[ssh-tunnel] connecting forward@host\n'
                           + 'remote port forwarding failed for listen port 18095\n')
            with patch.object(boot.time, 'time', side_effect=range(8)), \
                    self.assertRaisesRegex(SystemExit, 'remote port forwarding failed'):
                boot.wait_for_tunnel_ready('ssh', timeout_sec=5)

    def test_cf_tunnel_ignores_stale_error_and_honors_timeout(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(boot, 'LOG_DIR', Path(directory)), \
                patch.object(boot, '_tunnel_alive', return_value=True), \
                patch.object(boot.time, 'sleep'):
            log = Path(directory) / 'cloudflared.log'
            log.write_text('unauthorized before restart\n[cf-tunnel] starting\n')
            with patch.object(boot.time, 'time', side_effect=[0, 1, 2, 3, 4, 5]):
                boot.wait_for_tunnel_ready('cf', timeout_sec=10)
            log.write_text('unauthorized\n')
            with patch.object(boot.time, 'time', side_effect=range(10)), \
                    self.assertRaisesRegex(SystemExit, 'rejected tunnel token'):
                boot.wait_for_tunnel_ready('cf', timeout_sec=5)

    def test_parse_allowed_hosts_keeps_localhost_in_all_modes(self):
        for mode in ('cf', 'ssh', 'both'):
            hosts = boot.parse_allowed_hosts('gpu.example.com', mode)
            self.assertIn('127.0.0.1', hosts, mode)
            self.assertIn('localhost', hosts, mode)

    def test_selected_connectors_survive_and_hot_restart_leaves_them_running(self):
        for mode in ('cf', 'ssh', 'both'):
            for restart in (False, True):
                with self.subTest(mode=mode, restart=restart), \
                        patch.object(boot.shutil, 'which', return_value='/bin/tmux'), \
                        patch.object(boot, '_stop_old_comfyui'), \
                        patch.object(boot, '_kill_named_service'), \
                        patch.object(boot, '_stop_old_basalt'), \
                        patch.object(boot, 'start_runner'), \
                        patch.object(boot, 'wait_for_handover'), \
                        patch.object(boot, '_tunnel_alive', return_value=True), \
                        patch.object(boot, '_kill_tunnel_session') as stop, \
                        patch.object(boot, 'ensure_tunnel_runner') as start:
                    runners = {kind: (Path(kind), False) for kind in boot.tunnel_kinds(mode)}
                    boot._launch_decoupled_services(Path('basalt'), runners, restart)
                    started = {call.args[0] for call in start.call_args_list}
                    stopped = {call.args[0] for call in stop.call_args_list}
                    self.assertEqual(started, set() if restart else set(runners))
                    self.assertEqual(stopped, set() if restart else {'cf', 'ssh'} - set(runners))

    def test_hot_restart_revives_dead_tunnel_without_killing_live_ones(self):
        runners = {kind: (Path(kind), False) for kind in boot.tunnel_kinds('both')}
        with patch.object(boot.shutil, 'which', return_value='/bin/tmux'), \
                patch.object(boot, '_stop_old_comfyui'), \
                patch.object(boot, '_kill_named_service'), \
                patch.object(boot, '_stop_old_basalt'), \
                patch.object(boot, 'start_runner'), \
                patch.object(boot, '_tunnel_alive', side_effect=lambda kind: kind == 'cf'), \
                patch.object(boot, '_kill_tunnel_session') as stop, \
                patch.object(boot, 'ensure_tunnel_runner') as start:
            boot._launch_decoupled_services(Path('basalt'), runners, True)
            started = {call.args[0] for call in start.call_args_list}
            self.assertEqual(started, {'ssh'})
            stop.assert_not_called()


if __name__ == '__main__':
    unittest.main()
