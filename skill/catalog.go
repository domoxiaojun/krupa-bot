// Package catalog shares the exact download manifest with boot_g4 and ComfyUI.
package catalog

import (
	_ "embed"
	"encoding/json"
	"strings"
)

//go:embed scripts/model_catalog.json
var manifest []byte

type asset struct {
	Target string
	Bytes  int64
}

var data struct {
	Sizes   map[string]int64
	Packs   map[string][]asset
	H3      map[string]map[string]asset
	Presets map[string]string
}

func init() {
	if err := json.Unmarshal(manifest, &data); err != nil {
		panic(err)
	}
}

func Size(name string, fallback int64) int64 {
	if n := data.Sizes[name]; n > 0 {
		return n
	}
	return fallback
}

// H3Precision returns a normalized image:video:encoder:video_vae tuple.
func H3Precision(raw string) (string, bool) {
	raw = strings.ToLower(strings.TrimSpace(raw))
	if raw == "" {
		raw = "quality"
	}
	if p := data.Presets[raw]; p != "" {
		raw = p
	}
	q := strings.Split(raw, ":")
	if len(q) != 4 {
		return "", false
	}
	for j, k := range []string{"image", "video", "encoder", "video_vae"} {
		if data.H3[k][q[j]].Bytes == 0 {
			return "", false
		}
	}
	return raw, true
}

func MediaBytes(packs []string, precision string) int64 {
	p, ok := H3Precision(precision)
	if !ok {
		p = data.Presets["quality"]
	}
	q := strings.Split(p, ":")
	seen := make(map[string]bool)
	var total int64
	add := func(a asset) {
		if !seen[a.Target] {
			total += a.Bytes
			seen[a.Target] = true
		}
	}
	for _, k := range packs {
		switch k {
		case "h3_image":
			add(data.H3["image"][q[0]])
			add(data.H3["image_vae"]["fp16"])
			add(data.H3["encoder"][q[2]])
		case "h3_video", "h3_ref":
			add(data.H3[strings.TrimPrefix(k, "h3_")][q[1]])
			add(data.H3["encoder"][q[2]])
			add(data.H3["video_vae"][q[3]])
			add(data.H3["audio_vae"]["fp32"])
		default:
			for _, a := range data.Packs[k] {
				add(a)
			}
		}
	}
	return total
}
