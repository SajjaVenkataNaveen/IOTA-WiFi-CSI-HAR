// ESP32-C6, Arduino-ESP32 3.3.12 (ESP-IDF 5.5.5).
// Native USB: Tools -> USB CDC On Boot -> Enabled.
// Only loop() writes Serial. Callbacks copy real CSI into a bounded queue.
#include <Arduino.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include "esp_event.h"
#include "esp_idf_version.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

#if !CONFIG_IDF_TARGET_ESP32C6
#error "Select ESP32C6 Dev Module. This firmware targets ESP32-C6 only."
#endif
#if !ARDUINO_USB_CDC_ON_BOOT
#error "Enable Tools -> USB CDC On Boot for the board's native USB connector."
#endif
#if !CONFIG_ESP_WIFI_CSI_ENABLED
#error "This framework was built without Wi-Fi CSI support."
#endif

static const uint8_t TX_MAC[6] = {0x02, 0x49, 0x4f, 0x54, 0x41, 0x01};
static const uint8_t RX_MAC[6] = {0x02, 0x49, 0x4f, 0x54, 0x41, 0x02};
static constexpr uint8_t WIFI_CHANNEL = 6;
// 11g legacy L-LTF: 64 complex bins, two signed bytes per bin.
static constexpr size_t RAW_CSI_BYTES = 128;
// Always omit the first two complex bins, even when first_word_invalid=false.
// This removes any invalid first word while keeping vector length constant.
static constexpr size_t OMIT_BYTES = 4;
static constexpr uint32_t PROBE_MAGIC = 0x494f5441;

struct ProbePacket {
  uint32_t magic;
  uint32_t sequence;
  uint32_t tx_millis;
  uint8_t reserved[20];
};
static_assert(sizeof(ProbePacket) == 32, "TX/RX probe layout must match");

struct CsiRecord {
  uint32_t id;
  uint32_t timestamp;
  int rssi;
  int noise_floor;
  unsigned rate;
  unsigned channel;
  unsigned sig_len;
  unsigned rx_format;
  int8_t data[RAW_CSI_BYTES];
};

static QueueHandle_t csi_queue = nullptr;
static std::atomic<uint32_t> packets{0}, bad_probes{0}, last_probe_seq{0};
static std::atomic<uint32_t> csi_callbacks{0}, peer_csi{0}, invalid_csi{0};
static std::atomic<uint32_t> wrong_format{0}, queue_drops{0}, first_word_flags{0};
static std::atomic<uint32_t> last_raw_len{0}, last_rx_format{0};
static uint32_t serial_records = 0, usb_drops = 0, serial_errors = 0;

static void requireOk(esp_err_t result, const char *operation) {
  if (result == ESP_OK) return;
  while (true) {
    Serial.printf("# RX FATAL: %s: %s (0x%x); reset after fixing this.\n",
                  operation, esp_err_to_name(result), static_cast<unsigned>(result));
    delay(2000);
  }
}

static void onProbe(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
  if (!info || !info->src_addr || !info->des_addr ||
      memcmp(info->src_addr, TX_MAC, 6) != 0 ||
      memcmp(info->des_addr, RX_MAC, 6) != 0) return;
  if (!data || len != sizeof(ProbePacket)) {
    ++bad_probes;
    return;
  }
  ProbePacket probe;
  memcpy(&probe, data, sizeof(probe));
  if (probe.magic != PROBE_MAGIC) {
    ++bad_probes;
    return;
  }
  last_probe_seq.store(probe.sequence);
  ++packets;  // Independent confirmation that the TX payload reached RX.
}

static void onCsi(void *context, wifi_csi_info_t *info) {
  (void)context;
  ++csi_callbacks;
  if (!info) {
    ++invalid_csi;
    return;
  }
  if (memcmp(info->mac, TX_MAC, 6) != 0 ||
      memcmp(info->dmac, RX_MAC, 6) != 0) return;
  const uint32_t id = peer_csi.fetch_add(1);
  last_raw_len.store(info->len);
  last_rx_format.store(info->rx_ctrl.cur_bb_format);
  if (info->first_word_invalid) ++first_word_flags;
  // Never serialize NULL, truncated, odd, erroneous or unexpected CSI data.
  if (!info->buf || info->len != RAW_CSI_BYTES || info->rx_ctrl.rx_state != 0) {
    ++invalid_csi;
    return;
  }
  if (info->rx_ctrl.channel != WIFI_CHANNEL ||
      info->rx_ctrl.cur_bb_format != RX_BB_FORMAT_11G) {
    ++wrong_format;
    return;
  }
  CsiRecord record{};
  record.id = id;  // Local CSI callback sequence, not a guessed payload offset.
  record.timestamp = info->rx_ctrl.timestamp;
  record.rssi = info->rx_ctrl.rssi;
  record.noise_floor = info->rx_ctrl.noise_floor;
  record.rate = info->rx_ctrl.rate;
  record.channel = info->rx_ctrl.channel;
  record.sig_len = info->rx_ctrl.sig_len;
  record.rx_format = info->rx_ctrl.cur_bb_format;
  // IDF frees info/buf after return. The queue owns this complete copy.
  memcpy(record.data, info->buf, RAW_CSI_BYTES);
  if (xQueueSend(csi_queue, &record, 0) != pdTRUE) ++queue_drops;
}

static void writeCsi(const CsiRecord &record) {
  // Maximum: 124 signed byte values (<=5 chars each) plus metadata.
  char line[1024];
  int used = snprintf(line, sizeof(line),
      "CSI_DATA,%lu,02:49:4f:54:41:01,%d,%u,%d,0,0,%u,%lu,%u,%u,%u,0,\"[",
      static_cast<unsigned long>(record.id), record.rssi, record.rate,
      record.noise_floor, record.channel, static_cast<unsigned long>(record.timestamp),
      record.sig_len, record.rx_format, static_cast<unsigned>(RAW_CSI_BYTES - OMIT_BYTES));
  if (used < 0 || static_cast<size_t>(used) >= sizeof(line)) {
    ++serial_errors;
    return;
  }
  for (size_t index = OMIT_BYTES; index < RAW_CSI_BYTES; index += 2) {
    // Espressif stores [imaginary, real]. Export [I=real, Q=imaginary]
    // to match the Python variable names; amplitude is unchanged by this swap.
    const int added = snprintf(line + used, sizeof(line) - used, "%s%d,%d",
        index == OMIT_BYTES ? "" : ",", static_cast<int>(record.data[index + 1]),
        static_cast<int>(record.data[index]));
    if (added < 0 || static_cast<size_t>(added) >= sizeof(line) - used) {
      ++serial_errors;
      return;
    }
    used += added;
  }
  const int added = snprintf(line + used, sizeof(line) - used, "]\"\n");
  if (added < 0 || static_cast<size_t>(added) >= sizeof(line) - used) {
    ++serial_errors;
    return;
  }
  used += added;
  // Drop whole lines if USB is not being read; never block the Wi-Fi task.
  if (!Serial || Serial.availableForWrite() < used) {
    ++usb_drops;
    return;
  }
  if (Serial.write(reinterpret_cast<const uint8_t *>(line), used) == static_cast<size_t>(used)) {
    ++serial_records;
  } else {
    ++serial_errors;
    Serial.println();  // Resynchronize the next record after a USB disconnect.
  }
}

void setup() {
  Serial.setTxBufferSize(8192);
  Serial.begin(921600);
  Serial.setTxTimeoutMs(20);
  const uint32_t wait_start = millis();
  while (!Serial && millis() - wait_start < 3000) delay(10);
  Serial.printf("\n# IOTA RX boot; IDF=%s; serial=921600\n", esp_get_idf_version());
  csi_queue = xQueueCreate(16, sizeof(CsiRecord));
  requireOk(csi_queue ? ESP_OK : ESP_ERR_NO_MEM, "xQueueCreate");

  requireOk(esp_netif_init(), "esp_netif_init");
  requireOk(esp_event_loop_create_default(), "esp_event_loop_create_default");
  wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
  init.nvs_enable = false;
  requireOk(esp_wifi_init(&init), "esp_wifi_init");
  requireOk(esp_wifi_set_storage(WIFI_STORAGE_RAM), "esp_wifi_set_storage");
  requireOk(esp_wifi_set_mode(WIFI_MODE_STA), "esp_wifi_set_mode");
  requireOk(esp_wifi_set_mac(WIFI_IF_STA, RX_MAC), "esp_wifi_set_mac");
  requireOk(esp_wifi_set_protocol(WIFI_IF_STA,
      WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N), "esp_wifi_set_protocol");
  requireOk(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20), "esp_wifi_set_bandwidth");
  requireOk(esp_wifi_start(), "esp_wifi_start");
  requireOk(esp_wifi_set_ps(WIFI_PS_NONE), "esp_wifi_set_ps");
  requireOk(esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE), "esp_wifi_set_channel");

  requireOk(esp_now_init(), "esp_now_init");
  requireOk(esp_now_register_recv_cb(onProbe), "esp_now_register_recv_cb");
  esp_now_peer_info_t peer{};
  memcpy(peer.peer_addr, TX_MAC, sizeof(TX_MAC));
  peer.channel = WIFI_CHANNEL;
  peer.ifidx = WIFI_IF_STA;
  peer.encrypt = false;
  requireOk(esp_now_add_peer(&peer), "esp_now_add_peer");

  wifi_promiscuous_filter_t filter{};
  // ESP-NOW uses management action frames. Include them, not only DATA.
  filter.filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA;
  requireOk(esp_wifi_set_promiscuous_filter(&filter), "esp_wifi_set_promiscuous_filter");
  requireOk(esp_wifi_set_promiscuous(true), "esp_wifi_set_promiscuous");

  // C6 is a Wi-Fi 6 chip: wifi_csi_config_t aliases wifi_csi_acquire_config_t.
  // The older ESP32 lltf_en/htltf_en/manu_scale members do not exist here.
  wifi_csi_config_t csi{};
  csi.enable = true;
  csi.acquire_csi_legacy = true;  // Match TX's fixed 11g OFDM packets.
  csi.acquire_csi_ht20 = false;
  csi.acquire_csi_ht40 = false;
  csi.acquire_csi_su = false;
  csi.acquire_csi_mu = false;
  csi.acquire_csi_dcm = false;
  csi.acquire_csi_beamformed = false;
  csi.acquire_csi_he_stbc = 0;
  csi.val_scale_cfg = 0;
  csi.dump_ack_en = false;
  requireOk(esp_wifi_set_csi_rx_cb(onCsi, nullptr), "esp_wifi_set_csi_rx_cb");
  requireOk(esp_wifi_set_csi_config(&csi), "esp_wifi_set_csi_config");
  requireOk(esp_wifi_set_csi(true), "esp_wifi_set_csi");

  Serial.printf("# RX ready: mac=02:49:4f:54:41:02 peer=02:49:4f:54:41:01 channel=%u "
                "OFDM=6Mbps CSI_API_enabled=1; awaiting actual callbacks\n", WIFI_CHANNEL);
  Serial.println("# fft_gain/agc_gain unavailable in public C6 metadata: CSV uses 0 placeholders.");
  Serial.println("# CSI: raw_bytes=128 omit_first_bytes=4 output_values=124 output_pairs=62 order=I,Q");
  Serial.println("# CSV first_word=0: exported data already excludes the first word.");
  Serial.println("# type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,channel,local_timestamp,sig_len,rx_format,len,first_word,data");
}

void loop() {
  static uint32_t last_status = 0;
  CsiRecord record;
  if (xQueueReceive(csi_queue, &record, 0) == pdTRUE) writeCsi(record);
  else delay(1);

  const uint32_t now = millis();
  if (now - last_status >= 2000) {
    last_status = now;
    Serial.printf("# RX STATUS uptime_ms=%lu channel=%u packets=%lu last_probe_seq=%lu "
                  "csi_callbacks=%lu peer_csi=%lu serial_records=%lu invalid_csi=%lu "
                  "wrong_format=%lu raw_len=%lu rx_format=%lu first_word_flags=%lu "
                  "queue_drops=%lu usb_drops=%lu serial_errors=%lu bad_probes=%lu\n",
        static_cast<unsigned long>(now), WIFI_CHANNEL,
        static_cast<unsigned long>(packets.load()),
        static_cast<unsigned long>(last_probe_seq.load()),
        static_cast<unsigned long>(csi_callbacks.load()),
        static_cast<unsigned long>(peer_csi.load()),
        static_cast<unsigned long>(serial_records),
        static_cast<unsigned long>(invalid_csi.load()),
        static_cast<unsigned long>(wrong_format.load()),
        static_cast<unsigned long>(last_raw_len.load()),
        static_cast<unsigned long>(last_rx_format.load()),
        static_cast<unsigned long>(first_word_flags.load()),
        static_cast<unsigned long>(queue_drops.load()),
        static_cast<unsigned long>(usb_drops), static_cast<unsigned long>(serial_errors),
        static_cast<unsigned long>(bad_probes.load()));
  }
}
