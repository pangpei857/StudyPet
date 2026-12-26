"""Summarize one opt-in, chronological research export locally. No profile discovery."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from study_pet.history import KIND_LABELS
from study_pet.research_logger import FEEDBACK
from study_pet.support_policy import MOMENTS, STRATEGIES, TIMING_RATINGS


def _identifier(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{32}', value) is not None


def _code(mapping, name, choices):
    value = mapping.get(name) if isinstance(mapping, dict) else ''
    return value if isinstance(value, str) and value in choices else ''


def summarize(lines):
    """Deduplicate decisions, and attach optional responses only to an observed bubble.

    Older versions, interval timers and schedules have different denominators.
    Orphans from a rotated log are counted but do not create an invitation.
    """
    queued, dropped, delivered, faded = set(), set(), set(), set()
    bubbles, answers, timing, ratings = {}, {}, {}, {}
    unmatched = set()
    skipped = 0
    for line in lines:
        try:
            row = json.loads(line)
        except (ValueError, TypeError, RecursionError):
            skipped += 1
            continue
        if not isinstance(row, dict) or row.get('policy_version') != 'v3_adaptive_support':
            skipped += 1
            continue
        kind = _code(row, 'event_kind', KIND_LABELS)
        session, candidate = row.get('session_id'), row.get('candidate_id')
        if not kind or kind == 'break_due' or not _identifier(session) or not _identifier(candidate):
            skipped += 1
            continue
        trace = session, kind, candidate
        event = row.get('event_id')
        features = row.get('context_features')
        stage = row.get('stage')
        if stage == 'decision':
            decision = row.get('decision')
            level = _code(decision, 'action_level', ('A0', 'A1', 'A2', 'A3'))
            if level == 'A0':
                if decision.get('queued') is True:
                    queued.add(trace)
                elif decision.get('dropped_reason'):
                    dropped.add(trace)
            elif level == 'A1' and trace in queued:
                faded.add(trace)
            elif level in ('A2', 'A3') and _identifier(event):
                delivered.add(trace)
                moment = _code(features, 'moment', MOMENTS) or 'unknown'
                bubbles.setdefault((trace, event), (level, moment))
            continue
        if stage not in ('feedback', 'timing', 'outcome') or not _identifier(event):
            continue
        key = trace, event
        if key not in bubbles:
            unmatched.add(key)
            continue
        feedback = row.get('feedback')
        if stage == 'feedback':
            code = _code(feedback, 'code', FEEDBACK)
            if code and (key not in answers or code != 'ignored_timeout'):
                answers[key] = code
        elif stage == 'timing':
            value = _code(feedback, 'timing', TIMING_RATINGS)
            if value:
                timing[key] = value
        else:
            method = _code(features, 'strategy', STRATEGIES)
            value = _code(feedback, 'outcome', ('helpful', 'unhelpful'))
            if method and value:
                ratings[key, method] = value

    by_moment, by_method = defaultdict(Counter), defaultdict(Counter)
    for key, (_, moment) in bubbles.items():
        by_moment[moment]['shown'] += 1
        by_moment[moment][timing.get(key, 'unrated')] += 1
    for (_, method), rating in ratings.items():
        by_method[method][rating] += 1
    codes = Counter(value for key, value in answers.items()
                    if value != 'ignored_timeout' or key not in timing)
    return {
        'shown': len(bubbles),
        'immediate': sum(level == 'A3' for level, _ in bubbles.values()),
        'deferred': sum(level == 'A2' for level, _ in bubbles.values()),
        'queued': len(queued),
        'withdrawn_after_queue': len((queued & dropped) - delivered),
        'ambient_after_queue': len(faded - delivered - dropped),
        'queue_without_final_decision': len(queued - delivered - dropped - faded),
        'response_codes': dict(codes),
        'timing_rated': len(timing),
        'timing_by_moment': {k: dict(v) for k, v in by_moment.items()},
        'method_rated_events': len({key for key, _ in ratings}),
        'by_method': {k: dict(v) for k, v in by_method.items()},
        'unmatched_events': len(unmatched - bubbles.keys()),
        'out_of_scope_or_invalid_rows': skipped,
    }


def report(result):
    lines = [
        '# 主动学习支持回顾',
        '',
        f"这份记录中共展示 {result['shown']} 次普通邀请，其中当下 {result['immediate']} 次，"
        f"等候后 {result['deferred']} 次。记录到 {result['queued']} 个排队候选，"
        f"其中 {result['withdrawn_after_queue']} 个明确撤回，"
        f"{result['ambient_after_queue']} 个最终只做了无声动作，"
        f"{result['queue_without_final_decision']} 个没有最终判定。",
        '',
        f"有 {result['timing_rated']} 次给出了时机评价，"
        f"{result['method_rated_events']} 次评价了至少一种帮助方式。",
        '',
        '| 出现时机 | 展示 | 有点早 | 正合适 | 有点晚 | 当时不需要 | 未评价 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    for moment, values in result['timing_by_moment'].items():
        cells = (str(values.get(k, 0)) for k in ('shown','early','right','late','unneeded','unrated'))
        lines.append('| ' + MOMENTS[moment] + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '| 帮助方式 | 有用 | 没帮上 |', '| --- | ---: | ---: |']
    for method, values in result['by_method'].items():
        lines.append(f"| {STRATEGIES[method]} | {values.get('helpful',0)} | {values.get('unhelpful',0)} |")
    codes = result['response_codes']
    lines += [
        '', f"用户说明自己正在查资料 {codes.get('research', 0)} 次、在思考 {codes.get('thinking', 0)} 次、"
        f"在看书写题 {codes.get('paper', 0)} 次。",
        '', f"用户指出误识别 {codes.get('false_positive', 0)} 次，主动延后 {codes.get('snooze', 0)} 次。"
        f"有 {codes.get('ignored_timeout', 0)} 次记录了超时且未见后续明确回应或时机评价。",
        '',
        '按同一提醒和同一方法的最后评价计数。一条提醒可能试过多种方法。'
        '未评价和超时均不计为负面评价。记录只覆盖已采集的片段，不推断漏报、学习成效或因果关系。',
        '',
        f"仅汇总新版专注轮中的普通自动邀请。未纳入 {result['out_of_scope_or_invalid_rows']} 行，"
        f"另有 {result['unmatched_events']} 条反馈找不到对应的送达记录。",
    ]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='只读取指定的本机科研日志导出文件，输出汇总。')
    parser.add_argument('export', type=Path, help='按时间顺序导出的 JSONL')
    parser.add_argument('--json', action='store_true', help='输出汇总 JSON')
    args = parser.parse_args()
    try:
        with args.export.open(encoding='utf-8-sig', errors='replace') as stream:
            result = summarize(stream)
    except OSError:
        parser.error('无法读取指定的科研日志文件。')
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else report(result))


if __name__ == '__main__':
    main()
