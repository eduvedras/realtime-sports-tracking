#include "rtt/byte_tracker.h"

#include <algorithm>
#include <unordered_set>

#include "rtt/assignment.h"

namespace rtt {
namespace {

Vec4 tlwh_to_xyah(const float* tlwh) {
  Vec4 z;
  z << tlwh[0] + tlwh[2] / 2.0, tlwh[1] + tlwh[3] / 2.0, double(tlwh[2]) / tlwh[3], tlwh[3];
  return z;
}

}  // namespace

float iou(const Box& a, const Box& b) {
  // Same formula as Ultralytics bbox_ioa(iou=True): no +1 pixel convention, eps 1e-7.
  const float iw = std::max(0.f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
  const float ih = std::max(0.f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
  const float inter = iw * ih;
  const float uni = a.width() * a.height() + b.width() * b.height() - inter;
  return inter / (uni + 1e-7f);
}

Box ByteTracker::Track::xyxy() const {
  if (!has_state) return {tlwh[0], tlwh[1], tlwh[0] + tlwh[2], tlwh[1] + tlwh[3]};
  const double w = mean(2) * mean(3), h = mean(3);
  const double x = mean(0) - w / 2, y = mean(1) - h / 2;
  return {float(x), float(y), float(x + w), float(y + h)};
}

ByteTracker::ByteTracker(ByteTrackConfig cfg) : cfg_(cfg) {}

void ByteTracker::reset() {
  tracked_.clear();
  lost_.clear();
  frame_id_ = 0;
  next_id_ = 1;
}

void ByteTracker::activate(Track& t) {
  t.id = next_id_++;
  kf_.initiate(tlwh_to_xyah(t.tlwh), t.mean, t.cov);
  t.has_state = true;
  t.tracklet_len = 0;
  t.state = State::Tracked;
  // A new track is only "confirmed" on the very first frame; otherwise it must be matched again next frame.
  if (frame_id_ == 1) t.activated = true;
  t.frame_id = t.start_frame = frame_id_;
}

void ByteTracker::update_track(Track& t, const Track& det) {
  t.frame_id = frame_id_;
  ++t.tracklet_len;
  kf_.update(t.mean, t.cov, tlwh_to_xyah(det.tlwh));
  t.state = State::Tracked;
  t.activated = true;
  t.score = det.score;
  t.cls = det.cls;
}

void ByteTracker::reactivate(Track& t, const Track& det) {
  kf_.update(t.mean, t.cov, tlwh_to_xyah(det.tlwh));
  t.tracklet_len = 0;
  t.state = State::Tracked;
  t.activated = true;
  t.frame_id = frame_id_;
  t.score = det.score;
  t.cls = det.cls;
}

std::vector<float> ByteTracker::cost(const Pool& tracks, const Pool& dets, bool fuse) const {
  std::vector<float> c(tracks.size() * dets.size());
  for (size_t i = 0; i < tracks.size(); ++i) {
    const Box a = tracks[i]->xyxy();
    for (size_t j = 0; j < dets.size(); ++j) {
      const float sim = iou(a, dets[j]->xyxy());
      c[i * dets.size() + j] = fuse ? 1.f - sim * dets[j]->score : 1.f - sim;
    }
  }
  return c;
}

Tracks ByteTracker::update(const Detections& in) {
  ++frame_id_;
  Pool activated, refind, lost, removed;

  // 1. Split detections by score. Degenerate boxes are dropped (aspect = w/h would divide by zero).
  Pool high, low;
  for (const Detection& d : in) {
    const float w = d.box.width(), h = d.box.height();
    if (w <= 0 || h <= 0) continue;
    auto t = std::make_shared<Track>();
    t->tlwh[0] = d.box.x1;
    t->tlwh[1] = d.box.y1;
    t->tlwh[2] = w;
    t->tlwh[3] = h;
    t->score = d.score;
    t->cls = d.cls;
    if (d.score >= cfg_.track_high_thresh)
      high.push_back(std::move(t));
    else if (d.score > cfg_.track_low_thresh)
      low.push_back(std::move(t));
  }

  // 2. Tracked list = confirmed + unconfirmed (started last frame, never matched since).
  Pool unconfirmed, confirmed;
  for (auto& t : tracked_) (t->activated ? confirmed : unconfirmed).push_back(t);
  Pool pool = confirmed;
  pool.insert(pool.end(), lost_.begin(), lost_.end());

  // 3. Predict every confirmed and lost track forward one frame. Lost tracks don't grow or shrink.
  for (auto& t : pool) {
    if (t->state != State::Tracked) t->mean(7) = 0;
    kf_.predict(t->mean, t->cov);
  }

  // 4. First association: all predicted tracks vs. high-score detections, IoU fused with score.
  auto first = linear_assignment(cost(pool, high, cfg_.fuse_score), int(pool.size()), int(high.size()),
                                 cfg_.match_thresh);
  for (auto [i, j] : first.matches) {
    Track& t = *pool[i];
    if (t.state == State::Tracked) {
      update_track(t, *high[j]);
      activated.push_back(pool[i]);
    } else {
      reactivate(t, *high[j]);
      refind.push_back(pool[i]);
    }
  }

  // 5. Second association: tracks still unmatched (and not already lost) vs. low-score detections, IoU only.
  Pool remaining;
  for (int i : first.unmatched_rows)
    if (pool[i]->state == State::Tracked) remaining.push_back(pool[i]);
  std::vector<int> still_unmatched;
  if (!remaining.empty() && !low.empty()) {
    auto second = linear_assignment(cost(remaining, low, false), int(remaining.size()), int(low.size()), 0.5);
    for (auto [i, j] : second.matches) {
      update_track(*remaining[i], *low[j]);
      activated.push_back(remaining[i]);
    }
    still_unmatched = second.unmatched_rows;
  } else {
    for (int i = 0; i < int(remaining.size()); ++i) still_unmatched.push_back(i);
  }
  for (int i : still_unmatched) {
    remaining[i]->state = State::Lost;
    lost.push_back(remaining[i]);
  }

  // 6. Unconfirmed tracks get one chance with the leftover high-score detections; otherwise removed.
  Pool left;
  for (int j : first.unmatched_cols) left.push_back(high[j]);
  std::vector<int> new_candidates;
  if (unconfirmed.empty()) {
    for (int j = 0; j < int(left.size()); ++j) new_candidates.push_back(j);
  } else {
    auto third = linear_assignment(cost(unconfirmed, left, cfg_.fuse_score), int(unconfirmed.size()),
                                   int(left.size()), 0.7);
    for (auto [i, j] : third.matches) {
      update_track(*unconfirmed[i], *left[j]);
      activated.push_back(unconfirmed[i]);
    }
    for (int i : third.unmatched_rows) {
      unconfirmed[i]->state = State::Removed;
      removed.push_back(unconfirmed[i]);
    }
    new_candidates = third.unmatched_cols;
  }

  // 7. Start new tracks from confident leftovers.
  for (int j : new_candidates) {
    if (left[j]->score < cfg_.new_track_thresh) continue;
    activate(*left[j]);
    activated.push_back(left[j]);
  }

  // 8. Drop tracks lost for longer than the buffer.
  for (auto& t : lost_) {
    if (frame_id_ - t->frame_id > cfg_.track_buffer) {
      t->state = State::Removed;
      removed.push_back(t);
    }
  }

  // 9. Merge the pools (Ultralytics merge_track_pools): keep order, dedupe by id.
  auto ids_of = [](const Pool& p) {
    std::unordered_set<int> s;
    for (auto& t : p) s.insert(t->id);
    return s;
  };
  auto joint = [&](Pool a, const Pool& b) {
    auto ids = ids_of(a);
    for (auto& t : b)
      if (!ids.count(t->id)) a.push_back(t);
    return a;
  };
  Pool tracked;
  for (auto& t : tracked_)
    if (t->state == State::Tracked) tracked.push_back(t);
  tracked = joint(tracked, activated);
  tracked = joint(tracked, refind);

  auto tracked_ids = ids_of(tracked);
  Pool lost_pool;
  for (auto& t : lost_)
    if (!tracked_ids.count(t->id)) lost_pool.push_back(t);
  lost_pool.insert(lost_pool.end(), lost.begin(), lost.end());
  std::erase_if(lost_pool, [](const TrackPtr& t) { return t->state == State::Removed; });

  // 10. Remove duplicates between tracked and lost (IoU > 0.85): keep the longer-lived track.
  std::vector<char> drop_a(tracked.size(), 0), drop_b(lost_pool.size(), 0);
  for (size_t p = 0; p < tracked.size(); ++p) {
    const Box a = tracked[p]->xyxy();
    for (size_t q = 0; q < lost_pool.size(); ++q) {
      if (1.f - iou(a, lost_pool[q]->xyxy()) >= 0.15f) continue;
      const int age_p = tracked[p]->frame_id - tracked[p]->start_frame;
      const int age_q = lost_pool[q]->frame_id - lost_pool[q]->start_frame;
      (age_p > age_q ? drop_b[q] : drop_a[p]) = 1;
    }
  }
  tracked_.clear();
  lost_.clear();
  for (size_t p = 0; p < tracked.size(); ++p)
    if (!drop_a[p]) tracked_.push_back(tracked[p]);
  for (size_t q = 0; q < lost_pool.size(); ++q)
    if (!drop_b[q]) lost_.push_back(lost_pool[q]);

  Tracks out;
  for (auto& t : tracked_)
    if (t->activated) out.push_back({t->xyxy(), t->id, t->score, t->cls});
  return out;
}

}  // namespace rtt
