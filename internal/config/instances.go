package config

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Each directory is published atomically after the state and routing configuration exist.
// The original workdir is the main instance and never needs to be moved.
type Instance struct {
	Name    string `json:"name"`
	Account string `json:"account"`
	Route   string `json:"route"`
	Key     string `json:"key"`
}

var instanceName = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9_-]{0,11}$`)

// ValidInstanceName validates a name for a managed instance. Names are
// case-insensitively unique at the fleet layer, and main is reserved in any case.
func ValidInstanceName(name string) bool {
	return !strings.EqualFold(name, "main") && instanceName.MatchString(name)
}

var dnsName = regexp.MustCompile(`^[a-z0-9]+([.-][a-z0-9]+)*$`)

func (c *Config) DeploymentVars() map[string]string {
	dir := c.WorkDir
	if c.BaseDir != "" {
		dir = c.BaseDir
	}
	vars := ReadEnvFile(filepath.Join(dir, ".env"))
	if c.BaseDir != "" && c.WorkDir != "" && c.WorkDir != c.BaseDir {
		// The root workdir doubles as main. Never pass its billing project
		// or paired backend to a different instance's Google account.
		if _, local := vars["COLAB_ALLOC_PROJECT"]; local {
			delete(vars, "COLAB_ALLOC_PROJECT")
			delete(vars, "COLAB_ALLOC_BACKEND")
		}
		for k, v := range ReadEnvFile(filepath.Join(c.WorkDir, ".env")) {
			vars[k] = v
		}
	}
	for k, v := range c.Overrides {
		vars[k] = v
	}
	return vars
}

func (c *Config) RootValue(key, fallback string) string {
	if value := c.DeploymentVars()[key]; value != "" {
		return value
	}
	return envOrDefault(key, fallback)
}

// ReceiverPorts matches the environment inherited by the bundled sshd, independently
// of the remote port requested in an individual instance's workdir.
func ReceiverPorts() ([]string, error) {
	if os.Getenv("G4BOT_SSH_RECEIVER") != "1" {
		return nil, nil
	}
	raw := envOrDefault("SSH_TUNNEL_LISTEN_PORTS", envOrDefault("SSH_TUNNEL_REMOTE_PORT", "18090"))
	var ports []string
	for _, field := range strings.Split(raw, ",") {
		port, err := strconv.ParseUint(strings.TrimSpace(field), 10, 16)
		if err != nil || port == 0 {
			return nil, fmt.Errorf("SSH_TUNNEL_LISTEN_PORTS 含有无效端口")
		}
		ports = append(ports, strconv.FormatUint(port, 10))
	}
	return ports, nil
}

func (c *Config) SSHRemotePort() string {
	return c.RootValue("SSH_TUNNEL_REMOTE_PORT", c.RootValue("BASALT_PORT", "18060"))
}

func (c *Config) CheckReceiverPort() error {
	mode := c.EffectiveDeployment().TunnelMode
	if mode != "ssh" && mode != "both" {
		return nil
	}
	ports, err := ReceiverPorts()
	if err != nil {
		return err
	}
	if ports != nil && !slices.Contains(ports, c.SSHRemotePort()) {
		return fmt.Errorf("内置 SSH 接收端未放行端口 %s，已放行 %s", c.SSHRemotePort(), strings.Join(ports, ", "))
	}
	return nil
}

func (c *Config) Bind(i Instance) (*Config, error) {
	child := *c
	child.BoundAccount = i.Account
	if i.Name == "main" {
		return &child, nil
	}
	if !ValidInstanceName(i.Name) || !ValidAccountName(i.Account) || i.Key == "" {
		return nil, fmt.Errorf("实例配置无效")
	}
	child.BaseDir = c.WorkDir
	child.WorkDir = filepath.Join(c.WorkDir, "instances", i.Name)
	mode, target, _ := strings.Cut(i.Route, ":")
	v := map[string]string{"BASALT_KEY": i.Key, "COLAB_ACCOUNT": i.Account, "COLAB_SESSION": "g4_" + i.Name, "COLAB_KEEPALIVE_PEERS": i.Account, "TUNNEL_MODE": mode, "COLAB_MOUNT_DRIVE": "0", "COLAB_HANDOVER_FROM": ""}
	cfHost := target
	if mode == "both" {
		var found bool
		cfHost, target, found = strings.Cut(target, ":")
		if !found {
			return nil, fmt.Errorf("双入口格式为 both:CF域名:SSH转发端口")
		}
	}
	if mode != "cf" && mode != "both" && mode != "ssh" {
		return nil, fmt.Errorf("入口格式为 ssh:端口、cf:域名 或 both:域名:端口")
	}
	if mode != "ssh" {
		if !dnsName.MatchString(cfHost) || !strings.Contains(cfHost, ".") || len(cfHost) > 253 {
			return nil, fmt.Errorf("CF 入口应为独立的域名")
		}
		v["PUBLIC_HOST"] = cfHost
		v["PUBLIC_URL"] = "https://" + cfHost
		v["ALLOWED_HOSTS"] = cfHost + ",127.0.0.1,localhost"
		v["CF_TUNNEL_TOKEN_FILE"] = filepath.Join(child.WorkDir, "cf-tunnel.token")
	}
	if mode != "cf" {
		port, err := strconv.Atoi(target)
		if err != nil || port < 1 || port > 65535 {
			return nil, fmt.Errorf("SSH 入口端口无效")
		}
		target = strconv.Itoa(port)
		bind := c.RootValue("SSH_TUNNEL_BIND_ADDR", "127.0.0.1")
		host := strings.Trim(bind, "[]")
		if host == "0.0.0.0" || host == "::" {
			host = "127.0.0.1"
		}
		endpoint := url.URL{Scheme: "http", Host: net.JoinHostPort(host, target)}
		if raw := c.RootValue("SSH_TUNNEL_URL", ""); raw != "" {
			u, err := url.Parse(raw)
			if err != nil || u.Hostname() == "" || u.User != nil || (u.Scheme != "http" && u.Scheme != "https") || u.RawQuery != "" || u.Fragment != "" || u.Path != "" && u.Path != "/" {
				return nil, fmt.Errorf("SSH_TUNNEL_URL 须为可按端口访问的入口")
			}
			host = u.Hostname()
			endpoint = url.URL{Scheme: u.Scheme, Host: net.JoinHostPort(host, target)}
		}
		v["SSH_TUNNEL_REMOTE_PORT"] = target
		v["SSH_TUNNEL_URL"] = endpoint.String()
		if mode == "ssh" {
			v["PUBLIC_HOST"] = host
			v["PUBLIC_URL"] = endpoint.String()
			allowed := []string{host}
			for _, defHost := range []string{"127.0.0.1", "localhost"} {
				if !slices.Contains(allowed, defHost) {
					allowed = append(allowed, defHost)
				}
			}
			v["ALLOWED_HOSTS"] = strings.Join(allowed, ",")
		}
		v["SSH_TUNNEL_KEY_FILE"] = c.RootValue("SSH_TUNNEL_KEY_FILE", filepath.Join(c.WorkDir, "ssh-tunnel.key"))
		v["SSH_TUNNEL_KNOWN_HOSTS_FILE"] = c.RootValue("SSH_TUNNEL_KNOWN_HOSTS_FILE", filepath.Join(c.WorkDir, "ssh-tunnel.known_hosts"))
	}
	child.Overrides = v
	return &child, nil
}

func (c *Config) SaveInstance(i Instance, preset string) (*Config, *BotState, error) {
	if !ValidInstanceName(i.Name) {
		return nil, nil, fmt.Errorf("实例名须为 1–12 位字母、数字、下划线或连字符，以字母开头；main（不区分大小写）已保留")
	}
	if _, ok := LookupPreset(preset); !ok {
		return nil, nil, fmt.Errorf("未知模型预设 %s", preset)
	}
	if strings.TrimSpace(i.Key) == "" {
		if rootKey := strings.TrimSpace(c.RootValue("BASALT_KEY", "")); rootKey != "" {
			i.Key = rootKey
		} else {
			var buf [32]byte
			if _, err := rand.Read(buf[:]); err != nil {
				return nil, nil, err
			}
			i.Key = hex.EncodeToString(buf[:])
		}
	}
	child, err := c.Bind(i)
	if err != nil {
		return nil, nil, err
	}
	if err := child.CheckReceiverPort(); err != nil {
		return nil, nil, err
	}
	parent := filepath.Dir(child.WorkDir)
	if err = os.MkdirAll(parent, 0700); err != nil {
		return nil, nil, err
	}
	tmp, err := os.MkdirTemp(parent, ".new-")
	if err != nil {
		return nil, nil, err
	}
	defer os.RemoveAll(tmp)
	eff := child.EffectiveDeployment()
	if comfyOn, ok := NormalizeComfyUIEnabled(eff.ComfyUIEnabled); ok && comfyOn == "1" {
		if targetID, _, needed := ResolveComfyModelCorrection(preset, "", "", eff.ComfyUIPacks, true); needed {
			preset = targetID
		}
	}
	state := DefaultState(filepath.Join(tmp, "bot_state.json"))
	if err = state.Update(func(s *BotStateData) {
		s.ActiveAccount = i.Account
		s.SessionName = "g4_" + i.Name
		s.ModelPreset = preset
		s.ModelPresetSelected = true
		s.AutoRegrab = false
		s.KeepaliveEnabled = false
		s.ScheduleEnabled = false
	}); err != nil {
		return nil, nil, err
	}
	if err = os.Mkdir(filepath.Join(tmp, "logs"), 0700); err != nil {
		return nil, nil, err
	}
	if err = os.WriteFile(filepath.Join(tmp, "logs/manual_stop"), []byte("awaiting first deployment\n"), 0600); err != nil {
		return nil, nil, err
	}
	data, err := json.Marshal(i)
	if err != nil {
		return nil, nil, err
	}
	if err = os.WriteFile(filepath.Join(tmp, "instance.json"), data, 0600); err != nil {
		return nil, nil, err
	}
	if err = os.Rename(tmp, child.WorkDir); err != nil {
		return nil, nil, err
	}
	state.path = filepath.Join(child.WorkDir, "bot_state.json")
	return child, state, nil
}
