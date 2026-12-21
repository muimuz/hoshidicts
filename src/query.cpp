#include "hoshidicts/query.hpp"

#include <ankerl/unordered_dense.h>
#include <zstd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <ranges>
#include <string_view>
#include <vector>

#include "hash/phf.hpp"
#include "hoshidicts/deinflector.hpp"
#include "hoshidicts/importer.hpp"
#include "json/yomitan_parser.hpp"
#include "memory/memory.hpp"
#include "path_utils.hpp"

namespace {
bool in_bounds(const uint8_t* addr, const uint8_t* end, uint64_t len) {
  return addr != nullptr && end != nullptr && addr <= end &&
         len <= static_cast<uint64_t>(end - addr);
}

template <typename T>
bool try_read_val(const uint8_t*& addr, const uint8_t* end, T& out) {
  if (!in_bounds(addr, end, sizeof(T))) {
    return false;
  }
  std::memcpy(&out, addr, sizeof(T));
  addr += sizeof(T);
  return true;
}

bool try_read_str(const uint8_t*& addr, const uint8_t* end, uint32_t len, std::string_view& out) {
  if (!in_bounds(addr, end, len)) {
    return false;
  }
  out = std::string_view(reinterpret_cast<const char*>(addr), len);
  addr += len;
  return true;
}

bool try_read_ints(const uint8_t*& addr, const uint8_t* end, std::vector<int>& out) {
  uint16_t count = 0;
  if (!try_read_val(addr, end, count)) {
    return false;
  }
  if (!in_bounds(addr, end, static_cast<uint64_t>(count) * sizeof(int32_t))) {
    return false;
  }
  out.resize(count);
  for (int& value : out) {
    int32_t v = 0;
    std::memcpy(&v, addr, sizeof(int32_t));
    addr += sizeof(int32_t);
    value = v;
  }
  return true;
}

bool read_frequency(uint8_t type, const uint8_t* addr, const uint8_t* end, ParsedFrequency& out) {
  if (type == 1) {
    uint32_t size = 0;
    std::string_view json;
    if (!try_read_val(addr, end, size) || !try_read_str(addr, end, size, json)) {
      return false;
    }
    return yomitan_parser::parse_frequency(json, out);
  }
  uint16_t reading_len = 0;
  std::string_view reading;
  int32_t value = 0;
  uint16_t display_len = 0;
  std::string_view display_value;
  if (!try_read_val(addr, end, reading_len) ||
      !try_read_str(addr, end, reading_len, reading) ||
      !try_read_val(addr, end, value) ||
      !try_read_val(addr, end, display_len) ||
      !try_read_str(addr, end, display_len, display_value)) {
    return false;
  }
  out.reading = reading;
  out.value = value;
  out.display_value = display_value;
  return true;
}

bool read_pitch(uint8_t type, const uint8_t* addr, const uint8_t* end, ParsedPitch& out) {
  if (type == 1) {
    uint32_t size = 0;
    std::string_view json;
    if (!try_read_val(addr, end, size) || !try_read_str(addr, end, size, json)) {
      return false;
    }
    return yomitan_parser::parse_pitch(json, out);
  }
  uint16_t reading_len = 0;
  std::string_view reading;
  uint16_t pitch_count = 0;
  if (!try_read_val(addr, end, reading_len) ||
      !try_read_str(addr, end, reading_len, reading) ||
      !try_read_val(addr, end, pitch_count)) {
    return false;
  }
  // Each pitch accent requires at least int32_t + uint16_t + uint16_t + uint16_t = 10 bytes.
  if (!in_bounds(addr, end, static_cast<uint64_t>(pitch_count) * 10)) {
    return false;
  }
  out.reading = reading;
  out.pitches.resize(pitch_count);
  for (auto& accent : out.pitches) {
    int32_t position = 0;
    uint16_t pattern_len = 0;
    std::string_view pattern;
    if (!try_read_val(addr, end, position) ||
        !try_read_val(addr, end, pattern_len) ||
        !try_read_str(addr, end, pattern_len, pattern) ||
        !try_read_ints(addr, end, accent.nasal) ||
        !try_read_ints(addr, end, accent.devoice)) {
      return false;
    }
    accent.position = position;
    accent.pattern = pattern;
  }
  return true;
}

bool read_ipa(uint8_t type, const uint8_t* addr, const uint8_t* end, ParsedPitch& out) {
  if (type == 1) {
    uint32_t size = 0;
    std::string_view json;
    if (!try_read_val(addr, end, size) || !try_read_str(addr, end, size, json)) {
      return false;
    }
    return yomitan_parser::parse_ipa(json, out);
  }
  uint16_t reading_len = 0;
  std::string_view reading;
  uint16_t trans_count = 0;
  if (!try_read_val(addr, end, reading_len) ||
      !try_read_str(addr, end, reading_len, reading) ||
      !try_read_val(addr, end, trans_count)) {
    return false;
  }
  if (!in_bounds(addr, end, static_cast<uint64_t>(trans_count) * sizeof(uint16_t))) {
    return false;
  }
  out.reading = reading;
  out.transcriptions.resize(trans_count);
  for (auto& transcription : out.transcriptions) {
    uint16_t len = 0;
    std::string_view sv;
    if (!try_read_val(addr, end, len) || !try_read_str(addr, end, len, sv)) {
      return false;
    }
    transcription = sv;
  }
  return true;
}

ZSTD_DCtx* thread_dctx() {
  static thread_local std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> ctx(ZSTD_createDCtx(), ZSTD_freeDCtx);
  return ctx.get();
}
}

struct DictionaryQuery::DictionaryData {
  int version;
  hash::phf table;
  memory::mapped_file blobs;
  memory::mapped_file phf_table;
  memory::mapped_file media_index;
  std::mutex media_mutex;
  ankerl::unordered_dense::map<uint64_t, memory::mapped_file> media_views;
  ZSTD_DDict* zstd_dict = nullptr;

  ~DictionaryData() {
    memory::unmap(blobs);
    memory::unmap(phf_table);
    memory::unmap(media_index);
    for (const auto& [offset, view] : media_views) {
      memory::unmap(view);
    }
    ZSTD_freeDDict(zstd_dict);
  }
};

DictionaryQuery::DictionaryQuery() = default;
DictionaryQuery::~DictionaryQuery() = default;

DictionaryQuery::DictionaryQuery(DictionaryQuery&&) noexcept = default;
DictionaryQuery& DictionaryQuery::operator=(DictionaryQuery&&) noexcept = default;

DictionaryQuery::Dictionary::Dictionary() = default;
DictionaryQuery::Dictionary::~Dictionary() = default;

DictionaryQuery::Dictionary::Dictionary(Dictionary&&) noexcept = default;
DictionaryQuery::Dictionary& DictionaryQuery::Dictionary::operator=(Dictionary&&) noexcept = default;

void DictionaryQuery::add_dict(const std::string& path_utf8, DictionaryType type) {
  try {
    add_dict_(path_utf8, type);
  } catch (const std::exception&) {
  }
}

void DictionaryQuery::add_dict_(const std::string& path_utf8, DictionaryType type) {
  const std::filesystem::path path = path_utils::from_utf8(path_utf8);
  int version = 0;
  if (std::filesystem::is_regular_file(path / ".hoshidicts_5")) {
    version = 5;
  } else if (std::filesystem::is_regular_file(path / ".hoshidicts_4")) {
    version = 4;
  } else if (std::filesystem::is_regular_file(path / ".hoshidicts_3")) {
    version = 3;
  } else if (std::filesystem::is_regular_file(path / ".hoshidicts_2")) {
    version = 2;
  } else if (std::filesystem::is_regular_file(path / ".hoshidicts_1")) {
    version = 1;
  } else {
    return;
  }

  Dictionary dict;
  dict.path = path_utf8;
  Summary summary;
  std::ifstream index_file(path / "index.json", std::ios::binary);
  if (!index_file) {
    return;
  }
  std::string buf(std::istreambuf_iterator<char>(index_file), {});
  if (glz::read<glz::opts{.error_on_unknown_keys = false}>(summary, buf)) {
    return;
  }

  dict.name = summary.title.empty() ? path_utils::to_utf8(path.stem()) : summary.title;
  dict.styles = summary.styles;
  if (dict.styles.empty() && std::filesystem::exists(path / "styles.css")) {
    std::ifstream f(path / "styles.css");
    dict.styles = std::string(std::istreambuf_iterator<char>(f), {});
  }

  dict.data = std::make_unique<DictionaryData>();
  dict.data->version = version;

  if (!std::filesystem::exists(path / "phf.table") && !hash::phf::migrate(path)) {
    return;
  }
  dict.data->phf_table = memory::map_rd(path / "phf.table");
  if (!dict.data->phf_table) {
    return;
  }
  if (!dict.data->table.load(dict.data->phf_table.data, dict.data->phf_table.size)) {
    return;
  }

  dict.data->blobs = memory::map_rd(path / "blobs.bin");
  if (!dict.data->blobs) {
    return;
  }

  dict.data->media_index = memory::map_rd(path / "media.idx");

  if (std::filesystem::exists(path / "dict.zstd")) {
    std::ifstream f(path / "dict.zstd", std::ios::binary);
    const std::string blob(std::istreambuf_iterator<char>(f), {});
    dict.data->zstd_dict = ZSTD_createDDict(blob.data(), blob.size());
  }

  switch (type) {
    case TERM:
      term_dicts_.push_back(std::move(dict));
      break;
    case FREQ:
      freq_dicts_.push_back(std::move(dict));
      break;
    case PITCH:
      pitch_dicts_.push_back(std::move(dict));
      break;
    case KANJI:
      kanji_dicts_.push_back(std::move(dict));
      break;
  }
}

void DictionaryQuery::add_term_dict(const std::string& path) { add_dict(path, DictionaryQuery::DictionaryType::TERM); }

void DictionaryQuery::add_freq_dict(const std::string& path) { add_dict(path, DictionaryQuery::DictionaryType::FREQ); }

void DictionaryQuery::add_pitch_dict(const std::string& path) {
  add_dict(path, DictionaryQuery::DictionaryType::PITCH);
}

void DictionaryQuery::add_kanji_dict(const std::string& path) {
  add_dict(path, DictionaryQuery::DictionaryType::KANJI);
}

size_t DictionaryQuery::remove_dict(const std::string& path) {
  size_t removed = 0;
  for (auto* dicts : {&term_dicts_, &freq_dicts_, &pitch_dicts_, &kanji_dicts_}) {
    removed += std::erase_if(*dicts, [&path](const Dictionary& d) { return d.path == path; });
  }
  return removed;
}

bool DictionaryQuery::set_dict_order(const std::vector<std::string>& paths) {
  for (const auto& path : paths) {
    const auto loaded = [&path](const std::vector<Dictionary>& dicts) {
      return std::ranges::any_of(dicts, [&path](const Dictionary& d) { return d.path == path; });
    };
    if (!loaded(term_dicts_) && !loaded(freq_dicts_) && !loaded(pitch_dicts_) && !loaded(kanji_dicts_)) {
      return false;
    }
  }
  const auto rank = [&paths](const Dictionary& d) {
    const auto it = std::ranges::find(paths, d.path);
    return it == paths.end() ? paths.size() : static_cast<size_t>(it - paths.begin());
  };
  for (auto* dicts : {&term_dicts_, &freq_dicts_, &pitch_dicts_, &kanji_dicts_}) {
    std::ranges::stable_sort(*dicts, {}, rank);
  }
  return true;
}

std::vector<TermResult> DictionaryQuery::query(const std::string& expression) const {
  auto results = query_raw(expression);
  query_freq(results);
  query_pitch(results);
  for (auto& term : results) {
    materialize(term);
  }
  return results;
}

bool DictionaryQuery::has_match(std::string_view expression, uint32_t required_conditions) const {
  for (const auto& [path, name, styles, data] : term_dicts_) {
    auto location = data->table(expression);
    if (!location || !data->blobs.data || location->offset > data->blobs.size) {
      continue;
    }
    const uint8_t* const blobs_end = data->blobs.data + data->blobs.size;
    const uint8_t* index_addr = data->blobs.data + location->offset;

    uint32_t count = 1;
    if (!location->single && !try_read_val(index_addr, blobs_end, count)) {
      continue;
    }
    for (uint32_t i = 0; i < count; i++) {
      const uint8_t* blob_addr = index_addr;
      if (!location->single) {
        uint64_t blob_offset = 0;
        if (!try_read_val(index_addr, blobs_end, blob_offset) || blob_offset > data->blobs.size) {
          break;
        }
        blob_addr = data->blobs.data + blob_offset;
      }

      uint8_t type = 0;
      if (!try_read_val(blob_addr, blobs_end, type) || type != 0) {
        continue;
      }

      uint16_t expr_len = 0;
      std::string_view expr;
      uint16_t reading_len = 0;
      std::string_view reading;
      if (!try_read_val(blob_addr, blobs_end, expr_len) ||
          !try_read_str(blob_addr, blobs_end, expr_len, expr) ||
          !try_read_val(blob_addr, blobs_end, reading_len) ||
          !try_read_str(blob_addr, blobs_end, reading_len, reading)) {
        continue;
      }

      if (expr != expression && reading != expression) {
        continue;
      }

      if (required_conditions == 0) {
        return true;
      }

      constexpr uint64_t kGlossaryMetaBytes = sizeof(uint64_t) + sizeof(uint32_t);
      if (!in_bounds(blob_addr, blobs_end, kGlossaryMetaBytes)) {
        continue;
      }
      blob_addr += kGlossaryMetaBytes;  // glossary_offset + glossary_size

      uint8_t def_tags_size = 0;
      if (!try_read_val(blob_addr, blobs_end, def_tags_size) || !in_bounds(blob_addr, blobs_end, def_tags_size)) {
        continue;
      }
      blob_addr += def_tags_size;

      uint8_t rules_size = 0;
      std::string_view rules;
      if (!try_read_val(blob_addr, blobs_end, rules_size) ||
          !try_read_str(blob_addr, blobs_end, rules_size, rules) ||
          rules.empty()) {
        continue;
      }

      std::vector<std::string> tokens;
      size_t pos = 0;
      while (pos < rules.size()) {
        while (pos < rules.size() && (rules[pos] == ' ' || rules[pos] == '\t' || rules[pos] == '\n' || rules[pos] == '\r')) {
          pos++;
        }
        size_t start = pos;
        while (pos < rules.size() && rules[pos] != ' ' && rules[pos] != '\t' && rules[pos] != '\n' && rules[pos] != '\r') {
          pos++;
        }
        if (pos > start) {
          tokens.emplace_back(rules.substr(start, pos - start));
        }
      }
      if ((Deinflector::pos_to_conditions(tokens) & required_conditions) != 0) {
        return true;
      }
    }
  }
  return false;
}

std::vector<TermResult> DictionaryQuery::query_raw(const std::string& expression) const {
  std::map<std::pair<std::string_view, std::string_view>, TermResult> term_map;
  for (const auto& [path, name, styles, data] : term_dicts_) {
    if (!data || !data->blobs.data || data->blobs.size == 0) {
      continue;
    }
    auto location = data->table(expression);
    if (!location || location->offset >= data->blobs.size) {
      continue;
    }
    const uint8_t* const blobs_begin = data->blobs.data;
    const uint8_t* const blobs_end = blobs_begin + data->blobs.size;
    const uint8_t* index_addr = blobs_begin + static_cast<size_t>(location->offset);

    uint32_t count = 1;
    if (!location->single && !try_read_val(index_addr, blobs_end, count)) {
      continue;
    }
    for (uint32_t i = 0; i < count; i++) {
      const uint8_t* blob_addr = nullptr;
      if (location->single) {
        blob_addr = index_addr;
      } else {
        uint64_t blob_offset = 0;
        if (!try_read_val(index_addr, blobs_end, blob_offset)) {
          break;
        }
        if (blob_offset >= data->blobs.size) {
          continue;
        }
        blob_addr = blobs_begin + static_cast<size_t>(blob_offset);
      }

      // first byte encodes term (0), meta (1 or 3) or kanji (2) entry
      uint8_t type = 0;
      if (!try_read_val(blob_addr, blobs_end, type) || type != 0) {
        continue;
      }

      uint16_t expr_len = 0;
      std::string_view expr;
      uint16_t reading_len = 0;
      std::string_view reading;
      if (!try_read_val(blob_addr, blobs_end, expr_len) ||
          !try_read_str(blob_addr, blobs_end, expr_len, expr) ||
          !try_read_val(blob_addr, blobs_end, reading_len) ||
          !try_read_str(blob_addr, blobs_end, reading_len, reading)) {
        continue;
      }

      if (expr != expression && reading != expression) {
        continue;
      }

      uint64_t glossary_offset = 0;
      uint32_t glossary_size = 0;
      if (!try_read_val(blob_addr, blobs_end, glossary_offset) ||
          !try_read_val(blob_addr, blobs_end, glossary_size)) {
        continue;
      }
      if (glossary_offset > data->blobs.size ||
          static_cast<uint64_t>(glossary_size) > static_cast<uint64_t>(data->blobs.size) - glossary_offset) {
        continue;
      }

      uint8_t def_tags_size = 0;
      std::string_view definition_tags;
      uint8_t rules_size = 0;
      std::string_view rules;
      uint8_t term_tag_size = 0;
      std::string_view term_tags;
      if (!try_read_val(blob_addr, blobs_end, def_tags_size) ||
          !try_read_str(blob_addr, blobs_end, def_tags_size, definition_tags) ||
          !try_read_val(blob_addr, blobs_end, rules_size) ||
          !try_read_str(blob_addr, blobs_end, rules_size, rules) ||
          !try_read_val(blob_addr, blobs_end, term_tag_size) ||
          !try_read_str(blob_addr, blobs_end, term_tag_size, term_tags)) {
        continue;
      }

      bool blob_ok = true;
      if (data->version >= 2) {
        uint32_t redirect_count = 0;
        if (!try_read_val(blob_addr, blobs_end, redirect_count) ||
            !in_bounds(blob_addr, blobs_end, static_cast<uint64_t>(redirect_count) * sizeof(uint32_t) * 2)) {
          continue;
        }
        for (uint32_t r = 0; r < redirect_count; r++) {
          uint32_t form_of_len = 0;
          std::string_view skipped;
          uint32_t rule_count = 0;
          if (!try_read_val(blob_addr, blobs_end, form_of_len) ||
              !try_read_str(blob_addr, blobs_end, form_of_len, skipped) ||
              !try_read_val(blob_addr, blobs_end, rule_count) ||
              !in_bounds(blob_addr, blobs_end, static_cast<uint64_t>(rule_count) * sizeof(uint32_t))) {
            blob_ok = false;
            break;
          }
          for (uint32_t j = 0; j < rule_count; j++) {
            uint32_t rule_len = 0;
            if (!try_read_val(blob_addr, blobs_end, rule_len) ||
                !try_read_str(blob_addr, blobs_end, rule_len, skipped)) {
              blob_ok = false;
              break;
            }
          }
          if (!blob_ok) {
            break;
          }
        }
      }
      if (!blob_ok) {
        continue;
      }

      int score = 0;
      if (data->version >= 3) {
        int32_t raw_score = 0;
        if (!try_read_val(blob_addr, blobs_end, raw_score)) {
          continue;
        }
        score = raw_score;
      }

      GlossaryEntry entry;
      entry.dict_name = name;
      entry.definition_tags = definition_tags;
      entry.term_tags = term_tags;
      entry.compressed_data = blobs_begin + static_cast<size_t>(glossary_offset);
      entry.compressed_size = glossary_size;
      entry.zstd_dict = data->zstd_dict;

      auto [it, inserted] = term_map.try_emplace({expr, reading});
      if (inserted) {
        it->second = {.expression = std::string(expr),
                      .reading = std::string(reading),
                      .rules = std::string(rules),
                      .score = score,
                      .glossaries = {},
                      .frequencies = {}};
      } else {
        if (!rules.empty()) {
          if (!it->second.rules.empty()) {
            it->second.rules += " ";
          }
          it->second.rules += rules;
        }
        it->second.score = std::max(it->second.score, score);
      }
      it->second.glossaries.push_back(std::move(entry));
    }
  }

  return term_map | std::views::values | std::views::as_rvalue | std::ranges::to<std::vector>();
}

void DictionaryQuery::query_freq(std::vector<TermResult>& terms) const {
  for (auto& term : terms) {
    for (const auto& [path, name, styles, data] : freq_dicts_) {
      if (!data || !data->blobs.data || data->blobs.size == 0) {
        continue;
      }
      auto location = data->table(term.expression);
      if (!location || location->offset >= data->blobs.size) {
        continue;
      }
      const uint8_t* const blobs_begin = data->blobs.data;
      const uint8_t* const blobs_end = blobs_begin + data->blobs.size;
      const uint8_t* index_addr = blobs_begin + static_cast<size_t>(location->offset);

      uint32_t count = 1;
      if (!location->single && !try_read_val(index_addr, blobs_end, count)) {
        continue;
      }

      std::vector<Frequency> frequencies;
      for (uint32_t i = 0; i < count; i++) {
        const uint8_t* blob_addr = nullptr;
        if (location->single) {
          blob_addr = index_addr;
        } else {
          uint64_t blob_offset = 0;
          if (!try_read_val(index_addr, blobs_end, blob_offset)) {
            break;
          }
          if (blob_offset >= data->blobs.size) {
            continue;
          }
          blob_addr = blobs_begin + static_cast<size_t>(blob_offset);
        }

        uint8_t type = 0;
        if (!try_read_val(blob_addr, blobs_end, type) || (type != 1 && type != 3)) {
          continue;
        }

        uint16_t expr_len = 0;
        std::string_view expr;
        if (!try_read_val(blob_addr, blobs_end, expr_len) ||
            !try_read_str(blob_addr, blobs_end, expr_len, expr) ||
            expr != term.expression) {
          continue;
        }

        uint8_t mode_len = 0;
        std::string_view mode;
        if (!try_read_val(blob_addr, blobs_end, mode_len) ||
            !try_read_str(blob_addr, blobs_end, mode_len, mode) ||
            mode != "freq") {
          continue;
        }

        ParsedFrequency parsed;
        if (read_frequency(type, blob_addr, blobs_end, parsed)) {
          if (!parsed.reading.empty() && parsed.reading != term.reading) {
            continue;
          }
          frequencies.emplace_back(Frequency{.value = parsed.value, .display_value = std::move(parsed.display_value)});
        }
      }
      if (!frequencies.empty()) {
        term.frequencies.emplace_back(FrequencyEntry{.dict_name = name, .frequencies = std::move(frequencies)});
      }
    }
  }
}

void DictionaryQuery::query_pitch(std::vector<TermResult>& terms) const {
  for (auto& term : terms) {
    query_pitch(term);
  }
}

void DictionaryQuery::query_pitch(TermResult& term) const {
  for (const auto& [path, name, styles, data] : pitch_dicts_) {
    if (!data || !data->blobs.data || data->blobs.size == 0) {
      continue;
    }
    auto location = data->table(term.expression);
    if (!location || location->offset >= data->blobs.size) {
      continue;
    }
    const uint8_t* const blobs_begin = data->blobs.data;
    const uint8_t* const blobs_end = blobs_begin + data->blobs.size;
    const uint8_t* index_addr = blobs_begin + static_cast<size_t>(location->offset);

    uint32_t count = 1;
    if (!location->single && !try_read_val(index_addr, blobs_end, count)) {
      continue;
    }

    std::vector<Pitch> pitches;
    std::vector<std::string> transcriptions;
    for (uint32_t i = 0; i < count; i++) {
      const uint8_t* blob_addr = nullptr;
      if (location->single) {
        blob_addr = index_addr;
      } else {
        uint64_t blob_offset = 0;
        if (!try_read_val(index_addr, blobs_end, blob_offset)) {
          break;
        }
        if (blob_offset >= data->blobs.size) {
          continue;
        }
        blob_addr = blobs_begin + static_cast<size_t>(blob_offset);
      }

      uint8_t type = 0;
      if (!try_read_val(blob_addr, blobs_end, type) || (type != 1 && type != 3)) {
        continue;
      }

      uint16_t expr_len = 0;
      std::string_view expr;
      if (!try_read_val(blob_addr, blobs_end, expr_len) ||
          !try_read_str(blob_addr, blobs_end, expr_len, expr) ||
          expr != term.expression) {
        continue;
      }

      uint8_t mode_len = 0;
      std::string_view mode;
      if (!try_read_val(blob_addr, blobs_end, mode_len) ||
          !try_read_str(blob_addr, blobs_end, mode_len, mode)) {
        continue;
      }
      ParsedPitch parsed;
      if (mode == "pitch") {
        if (read_pitch(type, blob_addr, blobs_end, parsed)) {
          if (!parsed.reading.empty() && parsed.reading != term.reading) {
            continue;
          }
          for (auto& accent : parsed.pitches) {
            pitches.emplace_back(Pitch{.position = accent.position,
                                       .pattern = std::move(accent.pattern),
                                       .nasal = std::move(accent.nasal),
                                       .devoice = std::move(accent.devoice)});
          }
        }
      } else if (mode == "ipa") {
        if (read_ipa(type, blob_addr, blobs_end, parsed)) {
          if (!parsed.reading.empty() && parsed.reading != term.reading) {
            continue;
          }
          for (std::string_view transcription : parsed.transcriptions) {
            transcriptions.emplace_back(transcription);
          }
        }
      }
    }
    if (!pitches.empty() || !transcriptions.empty()) {
      term.pitches.emplace_back(PitchEntry{
          .dict_name = name,
          .pitches = std::move(pitches),
          .transcriptions = std::move(transcriptions),
      });
    }
  }
}

KanjiResult DictionaryQuery::query_kanji(const std::string& kanji) const {
  KanjiResult result;
  result.character = kanji;

  for (const auto& [path, name, styles, data] : kanji_dicts_) {
    if (!data || !data->blobs.data || data->blobs.size == 0) {
      continue;
    }
    auto location = data->table(kanji);
    if (!location || location->offset >= data->blobs.size) {
      continue;
    }
    const uint8_t* const blobs_begin = data->blobs.data;
    const uint8_t* const blobs_end = blobs_begin + data->blobs.size;
    const uint8_t* index_addr = blobs_begin + static_cast<size_t>(location->offset);

    uint32_t count = 1;
    if (!location->single && !try_read_val(index_addr, blobs_end, count)) {
      continue;
    }

    for (uint32_t i = 0; i < count; i++) {
      const uint8_t* blob_addr = nullptr;
      if (location->single) {
        blob_addr = index_addr;
      } else {
        uint64_t blob_offset = 0;
        if (!try_read_val(index_addr, blobs_end, blob_offset)) {
          break;
        }
        if (blob_offset >= data->blobs.size) {
          continue;
        }
        blob_addr = blobs_begin + static_cast<size_t>(blob_offset);
      }

      uint8_t type = 0;
      if (!try_read_val(blob_addr, blobs_end, type) || type != 2) {
        continue;
      }

      uint8_t char_len = 0;
      std::string_view char_sv;
      if (!try_read_val(blob_addr, blobs_end, char_len) ||
          !try_read_str(blob_addr, blobs_end, char_len, char_sv) ||
          char_sv != kanji) {
        continue;
      }

      uint16_t onyomi_len = 0;
      std::string_view onyomi;
      uint16_t kunyomi_len = 0;
      std::string_view kunyomi;
      uint16_t tags_len = 0;
      std::string_view tags;
      if (!try_read_val(blob_addr, blobs_end, onyomi_len) ||
          !try_read_str(blob_addr, blobs_end, onyomi_len, onyomi) ||
          !try_read_val(blob_addr, blobs_end, kunyomi_len) ||
          !try_read_str(blob_addr, blobs_end, kunyomi_len, kunyomi) ||
          !try_read_val(blob_addr, blobs_end, tags_len) ||
          !try_read_str(blob_addr, blobs_end, tags_len, tags)) {
        continue;
      }

      KanjiEntry entry;
      entry.dict_name = name;
      entry.onyomi = onyomi;
      entry.kunyomi = kunyomi;
      entry.tags = tags;

      uint16_t def_count = 0;
      if (!try_read_val(blob_addr, blobs_end, def_count) ||
          !in_bounds(blob_addr, blobs_end, static_cast<uint64_t>(def_count) * sizeof(uint16_t))) {
        continue;
      }
      bool entry_ok = true;
      for (uint16_t j = 0; j < def_count; j++) {
        uint16_t def_len = 0;
        std::string_view def;
        if (!try_read_val(blob_addr, blobs_end, def_len) ||
            !try_read_str(blob_addr, blobs_end, def_len, def)) {
          entry_ok = false;
          break;
        }
        entry.definitions.emplace_back(def);
      }
      if (!entry_ok) {
        continue;
      }

      uint16_t stat_count = 0;
      if (!try_read_val(blob_addr, blobs_end, stat_count) ||
          !in_bounds(blob_addr, blobs_end, static_cast<uint64_t>(stat_count) * sizeof(uint16_t) * 2)) {
        continue;
      }
      for (uint16_t j = 0; j < stat_count; j++) {
        uint16_t key_len = 0;
        std::string_view key;
        uint16_t val_len = 0;
        std::string_view val;
        if (!try_read_val(blob_addr, blobs_end, key_len) ||
            !try_read_str(blob_addr, blobs_end, key_len, key) ||
            !try_read_val(blob_addr, blobs_end, val_len) ||
            !try_read_str(blob_addr, blobs_end, val_len, val)) {
          entry_ok = false;
          break;
        }
        entry.stats.emplace(key, val);
      }
      if (!entry_ok) {
        continue;
      }

      result.entries.push_back(std::move(entry));
    }
  }

  return result;
}

std::string DictionaryQuery::decompress_glossary(const void* data, size_t size, const ZSTD_DDict_s* dict) {
  if (!data || size == 0) {
    return "";
  }

  unsigned long long decompressed_size = ZSTD_getFrameContentSize(data, size);
  if (decompressed_size == ZSTD_CONTENTSIZE_ERROR || decompressed_size == ZSTD_CONTENTSIZE_UNKNOWN) {
    return "";
  }

  std::string result;
  result.resize(decompressed_size);

  size_t actual_size = ZSTD_decompress_usingDDict(thread_dctx(), result.data(), result.size(), data, size, dict);
  if (ZSTD_isError(actual_size)) {
    return "";
  }

  result.resize(actual_size);
  return result;
}

void DictionaryQuery::materialize(TermResult& term) const {
  for (auto& g : term.glossaries) {
    g.glossary = decompress_glossary(g.compressed_data, g.compressed_size, g.zstd_dict);
  }
}

std::vector<char> DictionaryQuery::get_media_file(const std::string& dict_name, const std::string& media_path) const {
  auto view = get_media_file_view(dict_name, media_path);
  if (!view.data || view.size == 0) {
    return {};
  }
  return {view.data, view.data + view.size};
}

MediaFileView DictionaryQuery::get_media_file_view(const std::string& dict_name, const std::string& media_path) const {
  for (const auto& [path, name, styles, data] : term_dicts_) {
    if (name != dict_name) {
      continue;
    }

    const auto media_file = path_utils::from_utf8(path) / "media.bin";
    const intptr_t media = memory::open_rd(media_file);
    if (media == -1 || !data || !data->media_index || data->media_index.size < sizeof(uint32_t)) {
      if (media != -1) {
        memory::close_rd(media);
      }
      return {};
    }

    const uint8_t* ptr = data->media_index.data;
    const uint8_t* const idx_end = ptr + data->media_index.size;
    uint32_t count = 0;
    if (!try_read_val(ptr, idx_end, count)) {
      memory::close_rd(media);
      return {};
    }

    MediaFileView result{};
    std::string header(sizeof(uint16_t) + media_path.size() + sizeof(uint32_t), '\0');
    const size_t max_entries = (data->media_index.size - sizeof(uint32_t)) / sizeof(uint64_t);
    size_t left = 0;
    size_t right = std::min<size_t>(count, max_entries);
    while (left < right) {
      const size_t mid = left + (right - left) / 2;
      uint64_t record_offset;
      std::memcpy(&record_offset, data->media_index.data + sizeof(uint32_t) + mid * sizeof(uint64_t), sizeof(uint64_t));

      memory::read_at(media, record_offset, header.data(), header.size());
      const auto* record = reinterpret_cast<const uint8_t*>(header.data());
      const auto* const record_end = record + header.size();
      uint16_t path_size = 0;
      std::string_view indexed_path;
      if (!try_read_val(record, record_end, path_size) ||
          !try_read_str(record, record_end,
                        static_cast<uint32_t>(std::min<size_t>(path_size, header.size() - sizeof(uint16_t))),
                        indexed_path)) {
        break;
      }
      if (indexed_path < media_path) {
        left = mid + 1;
      } else if (indexed_path > media_path) {
        right = mid;
      } else {
        uint32_t blob_size = 0;
        if (!try_read_val(record, record_end, blob_size)) {
          break;
        }
        std::lock_guard lock(data->media_mutex);
        auto& view = data->media_views[record_offset];
        if (!view && blob_size > 0) {
          view = memory::map_rd(media_file, record_offset + header.size(), blob_size);
        }
        result = {.data = reinterpret_cast<const char*>(view.data), .size = view.data ? blob_size : 0};
        break;
      }
    }
    memory::close_rd(media);
    return result;
  }
  return {};
}

std::vector<DictionaryStyle> DictionaryQuery::get_styles() const {
  return term_dicts_ | std::views::filter([](const auto& d) { return !d.styles.empty(); }) |
         std::views::transform([](const auto& d) { return DictionaryStyle{d.name, d.styles}; }) |
         std::ranges::to<std::vector>();
}

std::vector<std::string> DictionaryQuery::get_freq_dict_order() const {
  return freq_dicts_ | std::views::transform([](const auto& d) { return d.name; }) | std::ranges::to<std::vector>();
}
