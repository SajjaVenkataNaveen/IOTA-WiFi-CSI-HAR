// ESP32-C6, Arduino-ESP32 3.3.12 (ESP-IDF 5.5.5).
// Open this sketch separately from esp32_c6_rx.ino.
// Native USB: Tools -> USB CDC On Boot -> Enabled.
#include <Arduino.h>
#include <atomic>
#include <cstring>
#include "esp_event.h"
#include "esp_idf_version.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_wifi.h"

#if !CONFIG_IDF_TARGET_ESP32C6
#error "Select ESP32C6 Dev Module. This firmware targets ESP32-C6 only."
#endif
#if !ARDUINO_USB_CDC_ON_BOOT
#error "Enable Tools -> USB CDC On Boot for the board's native USB connector."
#endif

// These locally administered MACs identify ONE pair. Change both sketches
// together if operating multiple pairs in the same room.
static const uint8_t TX_MAC[6] = {0x02, 0x49, 0x4f, 0x54, 0x41, 0x01};
static const uint8_t RX_MAC[6] = {0x02, 0x49, 0x4f, 0x54, 0x41, 0x02};
static constexpr uint8_t WIFI_CHANNEL = 6;
static constexpr uint32_t PACKET_INTERVAL_MS = 10;  // Target: 100 Hz.
static constexpr uint32_t PROBE_MAGIC = 0x494f5441;

struct ProbePacket {
  uint32_t magic;
  uint32_t sequence;
  uint32_t tx_millis;
  uint8_t reserved[20];
};
static_assert(sizeof(ProbePacket) == 32, "TX/RX probe layout must match");

static std::atomic<bool> send_pending{false};
static std::atomic<uint32_t> mac_ack_ok{0};
static std::atomic<uint32_t> mac_ack_fail{0};
static uint32_t submitted = 0;
static uint32_t submit_errors = 0;
static uint32_t skipped_busy = 0;
static uint32_t sequence = 0;
static ProbePacket probe{};

static void requireOk(esp_err_t result, const char *operation) {
  if (result == ESP_OK) return;
  while (true) {
    Serial.printf("# TX FATAL: %s: %s (0x%x); reset after fixing this.\n",
                  operation, esp_err_to_name(result), static_cast<unsigned>(result));
    delay(2000);
  }
}

// IDF 5.5 uses esp_now_send_info_t, not the older MAC-pointer signature.
// Never print or wait inside a Wi-Fi task callback.
static void onSent(const esp_now_send_info_t *info, esp_now_send_status_t status) {
  (void)info;
  if (status == ESP_NOW_SEND_SUCCESS) ++mac_ack_ok;
  else ++mac_ack_fail;
  send_pending.store(false);
}

void setup() {
  Serial.setTxBufferSize(8192);
  Serial.begin(921600);
  Serial.setTxTimeoutMs(20);
  const uint32_t wait_start = millis();
  while (!Serial && millis() - wait_start < 3000) delay(10);
  Serial.printf("\n# IOTA TX boot; IDF=%s; serial=921600\n", esp_get_idf_version());

  requireOk(esp_netif_init(), "esp_netif_init");
  requireOk(esp_event_loop_create_default(), "esp_event_loop_create_default");
  wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
  init.nvs_enable = false;  // No saved router credentials or flash writes needed.
  requireOk(esp_wifi_init(&init), "esp_wifi_init");
  requireOk(esp_wifi_set_storage(WIFI_STORAGE_RAM), "esp_wifi_set_storage");
  requireOk(esp_wifi_set_mode(WIFI_MODE_STA), "esp_wifi_set_mode");
  // Set MAC before esp_wifi_start(), while the interface is disabled.
  requireOk(esp_wifi_set_mac(WIFI_IF_STA, TX_MAC), "esp_wifi_set_mac");
  requireOk(esp_wifi_set_protocol(WIFI_IF_STA,
      WIFI_PROTOCOL_11B | WIFI_PROTOCOL_11G | WIFI_PROTOCOL_11N), "esp_wifi_set_protocol");
  requireOk(esp_wifi_set_bandwidth(WIFI_IF_STA, WIFI_BW_HT20), "esp_wifi_set_bandwidth");
  requireOk(esp_wifi_start(), "esp_wifi_start");
  requireOk(esp_wifi_set_ps(WIFI_PS_NONE), "esp_wifi_set_ps");
  requireOk(esp_wifi_set_channel(WIFI_CHANNEL, WIFI_SECOND_CHAN_NONE), "esp_wifi_set_channel");
  requireOk(esp_now_init(), "esp_now_init");
  requireOk(esp_now_register_send_cb(onSent), "esp_now_register_send_cb");

  esp_now_peer_info_t peer{};
  memcpy(peer.peer_addr, RX_MAC, sizeof(RX_MAC));
  peer.channel = WIFI_CHANNEL;
  peer.ifidx = WIFI_IF_STA;
  peer.encrypt = false;
  requireOk(esp_now_add_peer(&peer), "esp_now_add_peer");

  // ESP-NOW's default 1 Mbps DSSS rate does not provide OFDM CSI.
  // Explicitly use legacy OFDM 6 Mbps, with a 20 MHz channel.
  esp_now_rate_config_t rate{};
  rate.phymode = WIFI_PHY_MODE_11G;
  rate.rate = WIFI_PHY_RATE_6M;
  rate.ersu = false;
  rate.dcm = false;
  requireOk(esp_now_set_peer_rate_config(RX_MAC, &rate), "esp_now_set_peer_rate_config");

  probe.magic = PROBE_MAGIC;
  Serial.printf("# TX ready: mac=02:49:4f:54:41:01 peer=02:49:4f:54:41:02 "
                "channel=%u OFDM=6Mbps interval_ms=%lu; no router required\n",
                WIFI_CHANNEL, static_cast<unsigned long>(PACKET_INTERVAL_MS));
  Serial.println("# mac_ack_ok confirms radio delivery only; verify RX CSI separately.");
}

void loop() {
  static uint32_t last_send = 0;
  static uint32_t last_status = 0;
  const uint32_t now = millis();
  if (now - last_send >= PACKET_INTERVAL_MS) {
    last_send = now;  // Do not send bursts to catch up after a delay.
    if (send_pending.load()) {
      ++skipped_busy;
    } else {
      probe.sequence = sequence++;
      probe.tx_millis = now;
      send_pending.store(true);
      const esp_err_t result = esp_now_send(RX_MAC,
          reinterpret_cast<const uint8_t *>(&probe), sizeof(probe));
      if (result == ESP_OK) {
        ++submitted;
      } else {
        send_pending.store(false);
        ++submit_errors;
        // Rate-limited below; no per-packet serial messages.
      }
    }
  }
  if (now - last_status >= 2000) {
    last_status = now;
    Serial.printf("# TX STATUS uptime_ms=%lu channel=%u submitted=%lu mac_ack_ok=%lu "
                  "mac_ack_fail=%lu submit_errors=%lu skipped_busy=%lu pending=%u\n",
        static_cast<unsigned long>(now), WIFI_CHANNEL,
        static_cast<unsigned long>(submitted),
        static_cast<unsigned long>(mac_ack_ok.load()),
        static_cast<unsigned long>(mac_ack_fail.load()),
        static_cast<unsigned long>(submit_errors),
        static_cast<unsigned long>(skipped_busy), send_pending.load() ? 1 : 0);
  }
  delay(1);
}
