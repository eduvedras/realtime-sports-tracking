// Replay a detection file through the C++ ByteTrack tracker, for a 1:1 comparison with the Python
// reference (Ultralytics BYTETracker fed the very same detections).
//
//   rtt_track --dets dets.txt --out tracks.txt
// Input rows (MOT det format): frame, -1, x, y, w, h, score, ...   Output rows: frame, id, x, y, w, h, score, -1, -1, -1
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#include "rtt/byte_tracker.h"

int main(int argc, char** argv) {
  std::string in, out;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--dets") in = argv[i + 1];
    else if (a == "--out") out = argv[i + 1];
  }
  if (in.empty() || out.empty()) {
    std::puts("rtt_track --dets FILE --out FILE");
    return 2;
  }
  std::map<int, rtt::Detections> frames;
  int last = 0;
  std::ifstream f(in);
  for (std::string line; std::getline(f, line);) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream ss(line);
    int frame, id;
    float x, y, w, h, s;
    if (!(ss >> frame >> id >> x >> y >> w >> h >> s)) continue;
    frames[frame].push_back({{x, y, x + w, y + h}, s, 0});
    last = std::max(last, frame);
  }
  rtt::ByteTracker tracker;
  FILE* o = std::fopen(out.c_str(), "w");
  for (int fr = 1; fr <= last; ++fr) {  // frames with no detections still advance the tracker
    const auto it = frames.find(fr);
    const auto tracks = tracker.update(it == frames.end() ? rtt::Detections{} : it->second);
    for (const auto& t : tracks)
      std::fprintf(o, "%d,%d,%.2f,%.2f,%.2f,%.2f,%.5f,-1,-1,-1\n", fr, t.track_id, t.box.x1, t.box.y1, t.box.width(),
                   t.box.height(), t.score);
  }
  std::fclose(o);
  return 0;
}
