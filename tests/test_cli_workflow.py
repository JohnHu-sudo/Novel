import argparse
import json
import os
import tempfile
import unittest
import io
from contextlib import redirect_stderr
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from novel import cli
from novel.config import default_config, save_config, validate_config
from novel.project import init_project


class CwdMixin:
    def setUp(self):
        super().setUp()
        self._old_cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)

    def tearDown(self):
        os.chdir(self._old_cwd)
        self._tmp.cleanup()
        super().tearDown()


class ConfigTests(unittest.TestCase):
    def test_validate_config_rejects_unreasonable_max_tokens(self):
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        cfg['llm']['max_tokens'] = 6_000_000
        cfg['embedding']['base_url'] = ''
        cfg['embedding']['model'] = ''
        ok, errors, warnings = validate_config(cfg)
        self.assertFalse(ok)
        self.assertTrue(any('unreasonably high' in item for item in errors))
        self.assertTrue(any('embedding backend is disabled' in item for item in warnings))


class PlanTests(CwdMixin, unittest.TestCase):
    def _init_project(self, name='book'):
        paths = init_project(self.tmp_path, name, force=True)
        os.chdir(paths.root)
        return paths

    def test_parse_estimate_chapters_supports_range_formats(self):
        self.assertEqual(cli._parse_estimate_chapters(3), 3)
        self.assertEqual(cli._parse_estimate_chapters('3'), 3)
        self.assertEqual(cli._parse_estimate_chapters('1-3'), 2)
        self.assertEqual(cli._parse_estimate_chapters('?4'), 4)

    def test_parse_llm_json_object_accepts_fenced_or_nested_json(self):
        fenced = '```json\n{"book_premise":"测试设定"}\n```'
        nested = '"{\\"book_premise\\": \\"测试设定\\"}"'
        with_prefix = 'Here is the JSON:\n{"book_premise":"测试设定","x":1}'
        self.assertEqual(cli._parse_llm_json_object(fenced)['book_premise'], '测试设定')
        self.assertEqual(cli._parse_llm_json_object(nested)['book_premise'], '测试设定')
        self.assertEqual(cli._parse_llm_json_object(with_prefix)['book_premise'], '测试设定')

    def test_plan_idea_writes_outline_files_without_llm(self):
        paths = self._init_project('idea-book')
        result = cli._handle_plan_idea(
            argparse.Namespace(
                idea='A low-born traveler learns to organize people instead of chasing power.',
                genre='xianxia',
                tone='grim realism',
                target_volumes=3,
                overwrite=True,
            )
        )
        self.assertEqual(result, 0)
        global_outline = (paths.outline / 'global-outline.md').read_text(encoding='utf-8')
        volume_outline = (paths.outline / 'volume-01.md').read_text(encoding='utf-8')
        world_text = (paths.setting / 'world.md').read_text(encoding='utf-8')
        blueprint_text = (paths.setting / 'plot_blueprint.md').read_text(encoding='utf-8')
        characters = cli._load_yaml(paths.setting / 'characters.yml').get('characters', [])

        self.assertIn('Global Outline', global_outline)
        self.assertIn('Volume 01', volume_outline)
        self.assertIn('\u65f6\u4ee3\u4e0e\u5730\u57df', world_text)
        self.assertIn('\u5173\u952e\u8d44\u6e90', world_text)
        self.assertIn('Volume 01 Opening Conflict', blueprint_text)
        self.assertIn('Volume 01 Final Hook', blueprint_text)
        self.assertGreaterEqual(len(characters), 4)
        self.assertEqual(characters[0].get('id'), 'hero')
        self.assertIn('background', characters[0])
        self.assertIn('skills', characters[0])
        self.assertNotIn('林砚秋', world_text + blueprint_text)
        self.assertNotIn('沈青禾', world_text + blueprint_text)

    def test_plan_idea_fallback_does_not_leak_old_fixed_setting(self):
        paths = self._init_project('idea-nonfixed')
        result = cli._handle_plan_idea(
            argparse.Namespace(
                idea='一个少年在人人都有武魂的世界里觉醒出最弱武魂，却能看到别人武魂的缺陷与演化路线。',
                genre='玄幻',
                tone='热血成长',
                target_volumes=4,
                overwrite=True,
            )
        )

        self.assertEqual(result, 0)
        world_text = (paths.setting / 'world.md').read_text(encoding='utf-8')
        blueprint_text = (paths.setting / 'plot_blueprint.md').read_text(encoding='utf-8')
        characters_text = (paths.setting / 'characters.yml').read_text(encoding='utf-8')
        merged = world_text + '\n' + blueprint_text + '\n' + characters_text
        self.assertIn('人人都有武魂的世界', merged)
        self.assertNotIn('林砚秋', merged)
        self.assertNotIn('沈青禾', merged)
        self.assertNotIn('赵执事', merged)
        self.assertNotIn('周墨算盘', merged)

    def test_polish_txt_exports_plain_text_into_chapters_txt(self):
        paths = self._init_project('polish-txt-book')
        chapter = paths.chapters / '第001章.md'
        chapter.write_text('# 第001章 废人\n\n> "我偏要活下去。"\n\n- 他拖着伤腿往前走。\n', encoding='utf-8')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        save_config(paths.config_file, cfg)

        with patch.object(cli, 'generate_text', return_value='第001章 废人\n\n“我偏要活下去。”\n\n他拖着伤腿往前走。\n'):
            rc = cli._handle_polish_txt(argparse.Namespace(path=str(paths.root)))

        self.assertEqual(rc, 0)
        out_file = paths.root / 'chapters_txt' / '第001章.txt'
        self.assertTrue(out_file.exists())
        text = out_file.read_text(encoding='utf-8')
        self.assertIn('我偏要活下去', text)
        self.assertNotIn('# ', text)
        self.assertNotIn('> ', text)

    def test_polish_txt_accepts_chapters_directory_input(self):
        paths = self._init_project('polish-txt-chapters-dir')
        chapter = paths.chapters / '第002章.md'
        chapter.write_text('# 第002章 余波\n\n- 风更冷了。\n', encoding='utf-8')

        rc = cli._handle_polish_txt(argparse.Namespace(path=str(paths.chapters)))

        self.assertEqual(rc, 0)
        out_file = paths.root / 'chapters_txt' / '第002章.txt'
        self.assertTrue(out_file.exists())
        text = out_file.read_text(encoding='utf-8')
        self.assertIn('第002章 余波', text)
        self.assertIn('风更冷了。', text)

    def test_write_reports_missing_planning_when_no_chapter_plan_exists(self):
        paths = self._init_project('write-needs-planning')
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli._handle_write(
                argparse.Namespace(range='1', fast=False, minimal=False, dry_run=False, no_rag=False)
            )
        merged = out.getvalue() + err.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn('has not been planned yet', merged)
        self.assertIn('novel plan stories 1 --overwrite --allow-fallback', merged)
        self.assertIn('novel plan chapters 1 --overwrite', merged)

    def test_write_reports_continue_planning_when_target_exceeds_planned_range(self):
        paths = self._init_project('write-needs-more-planning')
        cli._dump_yaml(
            paths.outline / 'volume-01-chapters.yml',
            {
                'chapters': [
                    {
                        'chapter': 1,
                        'title': '已规划章节',
                        'story_unit_id': 'v01-s01',
                        'goal': 'test',
                    }
                ]
            },
        )
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = cli._handle_write(
                argparse.Namespace(range='3', fast=False, minimal=False, dry_run=False, no_rag=False)
            )
        merged = out.getvalue() + err.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn('Current plans only go up to chapter 0001', merged)
        self.assertIn('Continue planning first', merged)

    def test_generate_idea_outline_fills_missing_supporting_characters(self):
        paths = self._init_project('idea-llm-fill')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        def fake_generate_text(_cfg, *, user_prompt, **_kwargs):
            section_responses = {
                '## 核心想法': '## 核心想法\n- LLM generated premise\n',
                '## 主角成长弧线': '## 主角成长弧线\n- 韩知远从被动求生走向主动组局。\n',
                '## 世界钩子': '## 世界钩子\n- 底层想翻盘，必须先学会组织人与资源。\n',
                '## 世界概况': '## 世界概况\n- 资源与地位高度绑定。\n',
                '## 时代与地域': '## 时代与地域\n- 故事开在资源枯竭边区。\n',
                '## 社会结构': '## 社会结构\n- 宗门与矿区势力共同压住底层。\n',
                '## 资源与生产': '## 资源与生产\n- 修炼资源由上层统一切配。\n',
                '## 力量体系': '## 力量体系\n- 力量并不只看境界，还看谁能掌握流通节点。\n',
                '## 主要势力': '## 主要势力\n- 宗门、矿区互助会、地方豪强。\n',
                '## 核心矛盾': '## 核心矛盾\n- 底层只能被动承受抽取。\n',
                '## 核心约束': '## 核心约束\n- 任何公开结盟都会先被打压。\n',
                '## Opening': '## Opening\n- 韩知远被逼着在矿区做最危险的活。\n',
                '## Midpoint': '## Midpoint\n- 他发现只靠个人硬撑根本活不下去。\n',
                '## Finale': '## Finale\n- 他第一次把散乱的人组织成一股力量。\n',
                '## Volume 01 Opening Conflict': '## Volume 01 Opening Conflict\n- 矿区名额被豪强强占。\n',
                '## Volume 01 Midpoint Shift': '## Volume 01 Midpoint Shift\n- 主角意识到真正的筹码是人和信息。\n',
                '## Volume 01 Final Hook': '## Volume 01 Final Hook\n- 他的动作开始被更高层盯上。\n',
                '## 本卷定位': '## 本卷定位\n- 用一次底层自救行动立住主角路线。\n',
                '## 本卷主线目标': '## 本卷主线目标\n- 把分散的底层人手拧成可用力量。\n',
                '## 核心冲突': '## 核心冲突\n- 上层抽取资源\n- 底层互不信任\n',
                '## 关键阶段': '## 关键阶段\n- 被逼入局\n- 试探结盟\n- 首次反制\n- 更强势力注意到他\n',
                '## 卷一起点事件': '## 卷一起点事件\n- 韩知远所在矿队被推去送死。\n',
                '## 卷一中段变化': '## 卷一中段变化\n- 他第一次发现组织能力比硬拼更有效。\n',
                '## 卷一卷末钩子': '## 卷一卷末钩子\n- 一个更大的势力开始调查这股新冒头的力量。\n',
                '## 卷末状态': '## 卷末状态\n- 主角站稳第一步，但也被迫暴露。\n',
            }
            for heading, response in section_responses.items():
                if f'Now write only the section `{heading}`' in user_prompt:
                    return response
            if 'Write one protagonist card as YAML only.' in user_prompt:
                return 'character:\n  id: hero\n  name: 韩知远\n  role: protagonist\n  faction: 矿区底层\n  goal: 先活下来，再把底层人组织起来\n  flaw: 太习惯一个人扛事\n  worldview: 人不抱团就只能被一层层吃掉\n  background: 长期在矿区最底层求生\n  current_status: 刚被推到最危险的位置\n  skills:\n    - 观察局势\n    - 临场应对\n  resources:\n    - 少量熟人\n  relations: []\n'
            if 'Write supporting characters as YAML only.' in user_prompt:
                return 'characters:\n  - id: ally-custom\n    name: 顾行舟\n    role: supporting\n    faction: 矿工互助会\n    goal: 保住矿工互助会的火种\n    flaw: 太谨慎，不敢轻信新人\n    worldview: 人要先结成队伍，才能不被各个击破\n    background: 长期帮矿工们处理暗线联络\n    current_status: 正在暗中联络可信的人\n    skills:\n      - 联络\n      - 侦察\n    resources:\n      - 矿区人脉\n    relations: []\n'
            return 'cheats:\n  - id: group-ledger\n    owner: hero\n    name: 人势账册\n    source: 常年记账时养成的异常观察力\n    type: insight\n    rules:\n      - 能快速看清一群人之间的利害与裂缝\n      - 不能直接替代行动\n    cost: 每次强行梳理局势都会消耗精力\n    current_use: 卷一先用来判断谁能结盟\n'
        with patch.object(cli, 'generate_text', side_effect=fake_generate_text):
            payload, llm_used, note = cli._generate_idea_outline(
                paths,
                cfg,
                idea='Test idea',
                genre='xianxia',
                tone='grim realism',
                target_volumes=3,
            )

        self.assertTrue(llm_used)
        self.assertIn('LLM generated premise', payload['global_outline'])
        self.assertIn('split text calls', note)
        characters = payload['characters']['characters']
        self.assertEqual(characters[0]['name'], '韩知远')
        self.assertEqual(characters[1]['id'], 'ally-custom')
        self.assertEqual(characters[1]['name'], '顾行舟')
        self.assertGreaterEqual(len(characters), 4)
        self.assertEqual(characters[2]['name'], '同路人甲')
        self.assertEqual(characters[3]['name'], '对立者甲')

    def test_generate_characters_split_keeps_named_hero_when_support_generation_fails(self):
        paths = self._init_project('idea-character-split')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        fallback = cli._build_idea_outline_fallback('Test idea', '玄幻', '热血成长', 4)['characters']
        responses = [
            'character:\n  id: hero\n  name: 顾昭\n  role: protagonist\n  faction: 外门杂役\n  goal: 先摆脱最弱武魂的标签\n  flaw: 太急着证明自己\n  worldview: 命不是等来的，是从局里抢出来的\n  background: 出身旁支，从小被当成废人\n  current_status: 刚被逼到没有退路的位置\n  skills:\n    - 观察破绽\n    - 临场判断\n  resources:\n    - 少量样本\n  relations: []\n',
            'characters:\n  - id: ally-01\n    name: \n',
        ]
        with patch.object(cli, 'generate_text', side_effect=responses):
            payload, llm_count = cli._generate_characters_split(
                paths,
                cfg,
                idea='一个普通少年觉醒出最弱武魂，却能看见别人武魂的缺陷与演化路线。',
                genre='玄幻',
                tone='热血成长',
                global_outline_text='# Global Outline\n\n## 核心想法\n- test\n',
                world_text='# World\n\n## 世界概况\n- test\n',
                volume_text='# Volume 01\n\n## 本卷定位\n- test\n',
                fallback_characters=fallback,
            )

        characters = payload['characters']
        self.assertEqual(characters[0]['id'], 'hero')
        self.assertEqual(characters[0]['name'], '顾昭')
        self.assertGreaterEqual(len(characters), 4)
        self.assertEqual(llm_count, 1)
        logs = list((paths.logs / 'write').glob('plan-idea-characters-support-error-*.md'))
        self.assertTrue(logs)

    def test_plan_stories_blocks_on_empty_volume_outline_without_allow_fallback(self):
        paths = self._init_project('stories-book')
        (paths.outline / 'volume-01.md').write_text('# Volume 01\n', encoding='utf-8')
        result = cli._handle_plan_stories(argparse.Namespace(range='1', overwrite=True, allow_fallback=False))
        self.assertEqual(result, 1)
        data = cli._load_yaml(paths.outline / 'volume-01-stories.yml')
        self.assertEqual(data.get('stories', []), [])

    def test_plan_stories_can_fallback_when_allowed(self):
        paths = self._init_project('stories-fallback')
        (paths.outline / 'volume-01.md').write_text('# Volume 01\n', encoding='utf-8')
        result = cli._handle_plan_stories(argparse.Namespace(range='1', overwrite=True, allow_fallback=True))
        self.assertEqual(result, 0)
        data = cli._load_yaml(paths.outline / 'volume-01-stories.yml')
        self.assertGreater(len(data.get('stories', [])), 0)

    def test_plan_stories_fallback_uses_current_project_idea_instead_of_old_fixed_setting(self):
        paths = self._init_project('stories-nonfixed')
        cli._handle_plan_idea(
            argparse.Namespace(
                idea='一个少年在人人都有武魂的世界里觉醒出最弱武魂，却能看到别人武魂的缺陷与演化路线。',
                genre='玄幻',
                tone='热血成长',
                target_volumes=4,
                overwrite=True,
            )
        )
        (paths.outline / 'volume-01.md').write_text('# Volume 01\n', encoding='utf-8')
        result = cli._handle_plan_stories(argparse.Namespace(range='1', overwrite=True, allow_fallback=True))
        self.assertEqual(result, 0)
        stories_text = (paths.outline / 'volume-01-stories.yml').read_text(encoding='utf-8')
        self.assertIn('武魂', stories_text)
        self.assertNotIn('矿工', stories_text)
        self.assertNotIn('坊市', stories_text)
        self.assertNotIn('赵执事', stories_text)

    def test_plan_stories_and_chapters_produce_richer_fallback_shapes(self):
        paths = self._init_project('rich-plans')
        cli._handle_plan_idea(
            argparse.Namespace(
                idea='A reform-minded traveler tries to organize the oppressed in a xianxia frontier.',
                genre='xianxia',
                tone='grim realism',
                target_volumes=3,
                overwrite=True,
            )
        )
        result = cli._handle_plan_stories(argparse.Namespace(range='1', overwrite=True, allow_fallback=True))
        self.assertEqual(result, 0)
        stories = cli._load_yaml(paths.outline / 'volume-01-stories.yml').get('stories', [])
        self.assertGreaterEqual(len(stories), 4)
        self.assertTrue(stories[0].get('title'))
        self.assertTrue(stories[0].get('purpose'))
        self.assertTrue(stories[0].get('entry_state'))

        chapters_result = cli._handle_plan_chapters(argparse.Namespace(range='1', overwrite=True))
        self.assertEqual(chapters_result, 0)
        chapters = cli._load_yaml(paths.outline / 'volume-01-chapters.yml').get('chapters', [])
        self.assertGreater(len(chapters), 0)
        self.assertLessEqual(len(chapters), 12)
        self.assertTrue(chapters[0].get('summary'))
        self.assertTrue(chapters[0].get('done_when'))
        self.assertTrue(chapters[0].get('hook'))
        self.assertTrue(chapters[0].get('style_notes'))
        self.assertGreaterEqual(len(chapters[0].get('scenes', [])), 3)
        self.assertNotIn('?', chapters[0].get('style_notes', ''))
        for scene in chapters[0].get('scenes', []):
            self.assertTrue(scene.get('purpose'))
            self.assertTrue(scene.get('conflict'))
            self.assertTrue(scene.get('end_state'))
            self.assertNotIn('?', scene.get('purpose', ''))
            self.assertNotIn('?', scene.get('conflict', ''))
            self.assertNotIn('?', scene.get('end_state', ''))

    def test_plan_stories_recovers_with_split_calls_after_bulk_yaml_failure(self):
        paths = self._init_project('stories-split-recovery')
        (paths.outline / 'volume-01.md').write_text(
            '# Volume 01\n\n'
            '## 本卷定位\n- 卷一起盘先立住武魂世界规则与主角弱势处境。\n\n'
            '## 本卷主线目标\n- 拿到能改变评价与处境的第一次胜利。\n\n'
            '## 核心冲突\n- 被最弱武魂标签压制\n- 能力一旦暴露就会招来觊觎\n\n'
            '## 关键阶段\n- 受辱入局\n- 第一次观察破绽\n- 反制成功\n- 更大势力入场\n\n'
            '## 卷一起点事件\n- 宗门考核当众受辱。\n\n'
            '## 卷一中段变化\n- 发现自己看到的是武魂缺陷而非普通破绽。\n\n'
            '## 卷一卷末钩子\n- 真正的天才和大势力开始注意到他。\n\n'
            '## 卷末状态\n- 主角脱离最底层评价，但也失去低调空间。\n',
            encoding='utf-8',
        )
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        save_config(paths.config_file, cfg)
        responses = [
            'stories:\n  - id: v01-s01\n    title: "坏掉的标题""\n',
            'story:\n  id: v01-s01\n  title: 受辱入局\n  type: setup\n  purpose: 让主角在卷一起点真正卷入局中。\n  goal: 拿到继续行动的第一条线索。\n  conflicts:\n    - 最弱武魂标签压制\n    - 韩烈提前堵路\n  entry_state: 顾昭还没有真正的立足点。\n  exit_state: 顾昭拿到第一条关键线索。\n  key_turn: 他意识到问题背后另有更大势力。\n  focus_characters:\n    - 顾昭\n    - 林霜\n    - 韩烈\n  focus_factions:\n    - 宗门\n    - 韩家\n  stakes: 如果这一段失败，主角连起步资格都拿不到。\n  delivery: 交付卷一起点事件和第一重压迫。\n  estimate_chapters: 2-3\n  strands:\n    quest: 0.55\n    fire: 0.25\n    constellation: 0.20\n',
            'story:\n  id: v01-s02\n  title: 第一次试探\n  type: probe\n  purpose: 让顾昭第一次把观察能力投入实战。\n  goal: 验证这份能力是否足以撬开局面。\n  conflicts:\n    - 林霜不完全信任他\n    - 韩烈继续施压\n  entry_state: 顾昭有了线索，但还不敢押上全部。\n  exit_state: 顾昭确认自己看到的是武魂缺陷。\n  key_turn: 他成功拆穿一次表面优势。\n  focus_characters:\n    - 顾昭\n    - 林霜\n    - 韩烈\n  focus_factions:\n    - 宗门外门\n    - 韩家\n  stakes: 如果试探失败，主角会被当场踩死。\n  delivery: 交付能力首次奏效与局势升级。\n  estimate_chapters: 2-3\n  strands:\n    quest: 0.45\n    fire: 0.30\n    constellation: 0.25\n',
            'story:\n  id: v01-s03\n  title: 反制成功\n  type: escalation\n  purpose: 把主角从被动挨打推到第一次主动出手。\n  goal: 用缺陷视界赢下阶段胜利。\n  conflicts:\n    - 强敌察觉异常\n    - 主角暴露风险上升\n  entry_state: 顾昭开始摸清规则缝隙。\n  exit_state: 顾昭赢下第一次可见的翻身仗。\n  key_turn: 他当众反制了原本不可战胜的对手。\n  focus_characters:\n    - 顾昭\n    - 韩烈\n    - 许观\n  focus_factions:\n    - 韩家\n    - 黑市\n  stakes: 如果不能赢下这一战，前面的积累会全部作废。\n  delivery: 交付阶段胜利与更大关注。\n  estimate_chapters: 2-3\n  strands:\n    quest: 0.50\n    fire: 0.30\n    constellation: 0.20\n',
            'story:\n  id: v01-s04\n  title: 大势力入场\n  type: payoff\n  purpose: 收束卷一并抛出更大格局。\n  goal: 让顾昭意识到自己已经进入更大的棋局。\n  conflicts:\n    - 黑市和宗门都开始查他\n    - 林霜是否继续站队仍不确定\n  entry_state: 顾昭刚赢来第一步名声。\n  exit_state: 顾昭失去低调空间，却拿到更高层门票。\n  key_turn: 真正的大人物开始关注这份异常。\n  focus_characters:\n    - 顾昭\n    - 林霜\n    - 许观\n  focus_factions:\n    - 宗门\n    - 黑市\n  stakes: 如果处理不好后续压力，卷一胜利会立刻反噬。\n  delivery: 交付卷一收束和卷二钩子。\n  estimate_chapters: 2-3\n  strands:\n    quest: 0.45\n    fire: 0.35\n    constellation: 0.20\n',
        ]
        stdout = io.StringIO()
        with patch.object(cli, 'generate_text', side_effect=responses):
            with patch('sys.stdout', stdout):
                result = cli._handle_plan_stories(argparse.Namespace(range='1', overwrite=True, allow_fallback=True))

        self.assertEqual(result, 0)
        output = stdout.getvalue()
        self.assertIn('llm_used=True', output)
        self.assertIn('fallback_used=False', output)
        stories = cli._load_yaml(paths.outline / 'volume-01-stories.yml').get('stories', [])
        self.assertEqual(len(stories), 4)
        self.assertEqual(stories[0]['title'], '受辱入局')
        self.assertEqual(stories[3]['title'], '大势力入场')

    def test_plan_chapters_recovers_with_split_calls_after_bulk_yaml_failure(self):
        paths = self._init_project('chapters-split-recovery')
        stories = {
            'stories': [
                {
                    'id': 'v01-s01',
                    'title': '受辱入局',
                    'type': 'setup',
                    'purpose': '让主角真正卷入局中。',
                    'goal': '拿到继续行动的第一条线索。',
                    'conflicts': ['最弱武魂标签压制', '韩烈提前堵路'],
                    'entry_state': '顾昭还没有真正的立足点。',
                    'exit_state': '顾昭拿到第一条关键线索。',
                    'key_turn': '他意识到问题背后另有更大势力。',
                    'focus_characters': ['顾昭', '林霜', '韩烈'],
                    'focus_factions': ['宗门', '韩家'],
                    'stakes': '如果这一段失败，主角连起步资格都拿不到。',
                    'delivery': '交付卷一起点事件和第一重压迫。',
                    'estimate_chapters': '2-3',
                    'strands': {'quest': 0.55, 'fire': 0.25, 'constellation': 0.20},
                },
                {
                    'id': 'v01-s02',
                    'title': '第一次试探',
                    'type': 'probe',
                    'purpose': '让顾昭第一次把观察能力投入实战。',
                    'goal': '验证这份能力是否足以撬开局面。',
                    'conflicts': ['林霜不完全信任他', '韩烈继续施压'],
                    'entry_state': '顾昭有了线索，但还不敢押上全部。',
                    'exit_state': '顾昭确认自己看到的是武魂缺陷。',
                    'key_turn': '他成功拆穿一次表面优势。',
                    'focus_characters': ['顾昭', '林霜', '韩烈'],
                    'focus_factions': ['宗门外门', '韩家'],
                    'stakes': '如果试探失败，主角会被当场踩死。',
                    'delivery': '交付能力首次奏效与局势升级。',
                    'estimate_chapters': '2-3',
                    'strands': {'quest': 0.45, 'fire': 0.30, 'constellation': 0.25},
                },
            ]
        }
        cli._dump_yaml(paths.outline / 'volume-01-stories.yml', stories)
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        save_config(paths.config_file, cfg)
        responses = [
            'chapters:\n  - chapter: 1\n    title: "坏掉的章节""\n',
            'chapter:\n  chapter: 1\n  title: 受辱入局·起手\n  story_unit_id: v01-s01\n  goal: 让顾昭在最弱处境里先活下来。\n  strand: quest\n  summary: 顾昭在公开受辱后被逼着接下一桩危险差事。\n  done_when: 顾昭拿到第一条能继续行动的线索。\n  opening_state: 顾昭还没有真正立足点。\n  ending_state: 顾昭被迫带着线索进入更危险的位置。\n  hook: 他发现问题背后站着不该出现的人。\n  focus_characters:\n    - 顾昭\n    - 韩烈\n  focus_conflicts:\n    - 最弱武魂标签压制\n    - 韩烈提前堵路\n  twist: 顾昭意识到自己看到的不是偶然破绽。\n  target_words: 2600\n  style_notes: 节奏要快，冲突要实，章末必须挂钩子。\n  scenes:\n    - id: c001-s1\n      purpose: 开场立压迫与目标。\n      must_happen:\n        - 顾昭公开受辱\n      conflict: 顾昭必须先顶住当场羞辱。\n      target_words: 700\n      end_state: 顾昭被迫接下危险差事。\n    - id: c001-s2\n      purpose: 推进正面冲突并试探局势。\n      must_happen:\n        - 韩烈继续施压\n        - 顾昭开始观察破绽\n      conflict: 顾昭不能正面翻脸却必须找到活路。\n      target_words: 1000\n      end_state: 顾昭确认自己抓到了异常线索。\n    - id: c001-s3\n      purpose: 打出阶段结果并挂钩子。\n      must_happen:\n        - 顾昭拿到第一条线索\n        - 背后更大势力浮出水面\n      conflict: 顾昭若拿不到线索就会被彻底压死。\n      target_words: 900\n      end_state: 顾昭被迫进入更危险的位置。\n',
            'chapter:\n  chapter: 2\n  title: 受辱入局·逼压\n  story_unit_id: v01-s01\n  goal: 让顾昭把第一条线索变成真正筹码。\n  strand: quest\n  summary: 顾昭顶着压力追查线索，开始意识到局势不止表面那一层。\n  done_when: 顾昭确认真正的敌意来自更高层的安排。\n  opening_state: 顾昭带着线索进入更危险的位置。\n  ending_state: 顾昭意识到自己已经没有退路。\n  hook: 新的证据说明更大的局已经张开。\n  focus_characters:\n    - 顾昭\n    - 林霜\n  focus_conflicts:\n    - 顾昭缺乏筹码\n    - 更高层安排开始收网\n  twist: 林霜透露的只言片语让顾昭重新判断对手层级。\n  target_words: 2600\n  style_notes: 保持推进感，少解释，多碰撞。\n  scenes:\n    - id: c002-s1\n      purpose: 让顾昭带着压力继续推进。\n      must_happen:\n        - 顾昭追查线索\n      conflict: 顾昭必须在监视下继续行动。\n      target_words: 700\n      end_state: 顾昭锁定一个关键方向。\n    - id: c002-s2\n      purpose: 推出新的阻碍与关系变化。\n      must_happen:\n        - 林霜试探顾昭\n        - 更高层痕迹出现\n      conflict: 顾昭不能暴露太多却必须拿到更多信息。\n      target_words: 1000\n      end_state: 顾昭重新判断对手层级。\n    - id: c002-s3\n      purpose: 落下新结论并挂钩子。\n      must_happen:\n        - 顾昭确认更高层敌意\n        - 下一章压力明确\n      conflict: 顾昭若判断失误就会直接送命。\n      target_words: 900\n      end_state: 顾昭意识到自己已经没有退路。\n',
            'chapter:\n  chapter: 3\n  title: 第一次试探·起手\n  story_unit_id: v01-s02\n  goal: 让顾昭第一次把观察能力投入实战。\n  strand: quest\n  summary: 顾昭带着线索进入试探局，第一次尝试靠能力撬动局面。\n  done_when: 顾昭确认自己看到的是武魂缺陷而非普通破绽。\n  opening_state: 顾昭有了线索，但还不敢押上全部。\n  ending_state: 顾昭确认自己的能力可以真正改变局势。\n  hook: 他拆穿的那个人开始反查他。\n  focus_characters:\n    - 顾昭\n    - 林霜\n    - 韩烈\n  focus_conflicts:\n    - 林霜不完全信任他\n    - 韩烈继续施压\n  twist: 顾昭第一次看清武魂缺陷的完整轮廓。\n  target_words: 2600\n  style_notes: 强调首次奏效的爽点，但保留风险感。\n  scenes:\n    - id: c003-s1\n      purpose: 把试探局立起来。\n      must_happen:\n        - 顾昭决定动用能力\n      conflict: 他若押错就会提前暴露。\n      target_words: 700\n      end_state: 顾昭踏进试探局。\n    - id: c003-s2\n      purpose: 让能力首次正面起效。\n      must_happen:\n        - 顾昭看清关键缺陷\n        - 林霜开始改变态度\n      conflict: 顾昭必须在不暴露底牌的前提下证明自己。\n      target_words: 1000\n      end_state: 顾昭第一次撬动局面。\n    - id: c003-s3\n      purpose: 打出结果并埋下反查风险。\n      must_happen:\n        - 顾昭确认能力真实有效\n        - 对手开始反查\n      conflict: 爽点之后立刻要接住反噬。\n      target_words: 900\n      end_state: 顾昭确认自己的能力可以真正改变局势。\n',
            'chapter:\n  chapter: 4\n  title: 第一次试探·逼压\n  story_unit_id: v01-s02\n  goal: 把第一次成功转成真正的阶段性主动权。\n  strand: quest\n  summary: 顾昭在第一次得手后迅速承受反噬，必须把短暂优势变成筹码。\n  done_when: 顾昭拿到能进入下一阶段的主动权。\n  opening_state: 顾昭确认自己的能力可以真正改变局势。\n  ending_state: 顾昭拿到短暂主动，却被更多人盯上。\n  hook: 更强的人开始把他列为目标。\n  focus_characters:\n    - 顾昭\n    - 韩烈\n    - 林霜\n  focus_conflicts:\n    - 反噬开始出现\n    - 更强的人开始关注他\n  twist: 顾昭发现自己的每一次成功都会留下痕迹。\n  target_words: 2600\n  style_notes: 冲突连续推进，结尾必须抬高风险。\n  scenes:\n    - id: c004-s1\n      purpose: 接住成功后的反噬。\n      must_happen:\n        - 顾昭被人重新审视\n      conflict: 顾昭不能暴露底牌却必须守住成果。\n      target_words: 700\n      end_state: 顾昭意识到成功已经带来新敌意。\n    - id: c004-s2\n      purpose: 把短暂优势变成实际筹码。\n      must_happen:\n        - 顾昭利用新优势推进局面\n      conflict: 他要在更大压力下保住主动权。\n      target_words: 1000\n      end_state: 顾昭拿到进入下一阶段的资格。\n    - id: c004-s3\n      purpose: 章末抬高风险并挂钩子。\n      must_happen:\n        - 更强的人开始关注他\n      conflict: 顾昭必须为更大的冲突做准备。\n      target_words: 900\n      end_state: 顾昭拿到短暂主动，却被更多人盯上。\n',
        ]
        stdout = io.StringIO()
        with patch.object(cli, 'generate_text', side_effect=responses):
            with patch('sys.stdout', stdout):
                result = cli._handle_plan_chapters(argparse.Namespace(range='1', overwrite=True))

        self.assertEqual(result, 0)
        output = stdout.getvalue()
        self.assertIn('llm_used=True', output)
        self.assertIn('fallback_used=False', output)
        chapters = cli._load_yaml(paths.outline / 'volume-01-chapters.yml').get('chapters', [])
        self.assertGreaterEqual(len(chapters), 4)
        self.assertEqual(chapters[0]['title'], '受辱入局·起手')
        self.assertGreaterEqual(len(chapters[0].get('scenes', [])), 3)
        self.assertEqual(chapters[0]['scenes'][0]['id'], 'c001-s1')

    def test_generate_idea_outline_uses_english_prompt_template(self):
        paths = self._init_project('idea-prompt-language')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        calls: list[tuple[str, str]] = []

        def fake_generate_text(_cfg, *, system_prompt, user_prompt, **_kwargs):
            calls.append((system_prompt, user_prompt))
            if 'global-outline.md' in user_prompt:
                return '# Global Outline\n\n## 核心想法\n- Prompt capture premise\n\n## 主角成长弧线\n- 林砚秋从被裹挟走向主动落子。\n\n## 世界钩子\n- 越在底层，越要学会借势。\n'
            if 'world.md' in user_prompt:
                return '# World\n\n## 世界概况\n- 这是一个宗门与世俗权力缠绕的世界。\n\n## 时代与地域\n- 仙凡交界的边州。\n\n## 社会结构\n- 宗门、豪族和官府彼此制衡。\n\n## 资源与生产\n- 灵材、地脉与劳役共同支撑秩序。\n\n## 力量体系\n- 修行既看资质，也看资源入口。\n\n## 主要势力\n- 宗门、豪族、地方官府。\n\n## 核心矛盾\n- 底层被迫为上层秩序付账。\n\n## 核心约束\n- 主角不能公开暴露真实筹码。\n'
            if 'plot_blueprint.md' in user_prompt:
                return '# Plot Blueprint\n\n## Opening\n- 林砚秋被卷入一场失控的宗门事务。\n\n## Midpoint\n- 他第一次主动利用规则反制对手。\n\n## Finale\n- 赢下局部主动权后惹来更大压力。\n\n## Volume 01 Opening Conflict\n- 初入局时背上不该承担的代价。\n\n## Volume 01 Midpoint Shift\n- 发现规则并非铁板一块。\n\n## Volume 01 Final Hook\n- 更高层的人注意到他。\n'
            if 'volume-01.md' in user_prompt:
                return '# Volume 01\n\n## 本卷定位\n- 先立主角处境，再立他的破局方式。\n\n## 本卷主线目标\n- 拿到第一次真正的主动权。\n\n## 核心冲突\n- 被安排的命运\n- 不能暴露的筹码\n\n## 关键阶段\n- 被迫入局\n- 找到缝隙\n- 反制成功\n- 更大压力到来\n\n## 卷一起点事件\n- 林砚秋被推上台前背锅。\n\n## 卷一中段变化\n- 他发现制度缝隙就是第一把刀。\n\n## 卷一卷末钩子\n- 更高层势力开始调查他。\n\n## 卷末状态\n- 他不再只是局中棋子。\n'
            if 'characters.yml' in user_prompt:
                return 'characters:\n  - id: hero\n    name: 林砚秋\n    role: protagonist\n    faction: 边州散修\n    goal: 不再替别人付账\n    flaw: 太能忍，容易把压力攒到失控\n    worldview: 规则不是用来信的，是用来拆的\n    background: 长年混在仙凡交界地带\n    current_status: 刚刚被卷进更大的局\n    skills:\n      - 观察规则漏洞\n      - 临场取舍\n    resources:\n      - 边州熟路\n    relations: []\n  - id: ally-01\n    name: 苏照\n    role: supporting\n    faction: 地方官府\n    goal: 保住自己的位置\n    flaw: 顾虑太多\n    worldview: 活下去比道理重要\n    background: 长期夹在多方势力之间\n    current_status: 想借主角试探局势\n    skills:\n      - 递消息\n      - 打圆场\n    resources:\n      - 官面渠道\n    relations: []\n  - id: rival-01\n    name: 岳横\n    role: antagonist\n    faction: 宗门外执\n    goal: 先压死所有可能搅局的人\n    flaw: 过于相信权势\n    worldview: 秩序只为强者服务\n    background: 习惯把底层当消耗品\n    current_status: 已经盯上主角\n    skills:\n      - 施压\n      - 调动资源\n    resources:\n      - 宗门权限\n    relations: []\n  - id: swing-01\n    name: 祁弦\n    role: supporting\n    faction: 豪族旁支\n    goal: 给自己换一条更好的路\n    flaw: 立场摇摆\n    worldview: 谁能赢就帮谁\n    background: 在多方势力中讨生活\n    current_status: 还在观望\n    skills:\n      - 试探\n      - 周旋\n    resources:\n      - 豪族关系\n    relations: []\n'
            return 'cheats:\n  - id: hidden-ledger\n    owner: hero\n    name: 暗账灵识\n    source: 幼年时留下的一道旧印\n    type: insight\n    rules:\n      - 能察觉权力与资源流向里的异常\n      - 只能看见线索，不能代替行动\n    cost: 每次追索都会加重精神负担\n    current_use: 卷一先用来找出真正的受益者\n'

        with patch.object(cli, 'generate_text', side_effect=fake_generate_text):
            payload, llm_used, note = cli._generate_idea_outline(
                paths,
                cfg,
                idea='A Chinese xianxia story about people organizing at the bottom.',
                genre='仙侠',
                tone='现实主义',
                target_volumes=6,
            )

        self.assertTrue(llm_used)
        self.assertGreaterEqual(len(calls), 6)
        systems = '\n'.join(item[0] for item in calls)
        users = '\n'.join(item[1] for item in calls)
        self.assertIn('Write Chinese markdown only', systems)
        self.assertIn('Return YAML only, no code fences.', systems)
        self.assertIn('Idea:', users)
        self.assertIn('Write the file global-outline.md in Chinese markdown only.', users)
        self.assertIn('Write the file characters.yml as YAML only.', users)
        self.assertIn('Existing cheats YAML', users)
        self.assertIn('Now write only the section', users)
        self.assertNotIn('问题：', users)
        self.assertIn('Prompt capture premise', payload['global_outline'])
        self.assertIn('split text calls', note)

    def test_generate_idea_outline_preserves_existing_substantive_cheat(self):
        paths = self._init_project('idea-existing-cheat')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        cli._dump_yaml(
            paths.setting / 'cheats.yml',
            {
                'cheats': [
                    {
                        'id': 'martial-eye',
                        'owner': 'hero',
                        'name': '缺陷视界',
                        'source': '残缺武魂与古碑共鸣后觉醒',
                        'type': 'insight',
                        'rules': ['能看到别人武魂缺陷与演化路线', '无法直接提升战力'],
                        'cost': '每次深看都会透支精神并暴露异常',
                        'current_use': '前期用于拆解天才的优势并寻找反制点',
                    }
                ]
            },
        )
        captured_users: list[str] = []

        def fake_generate_text(_cfg, *, user_prompt, **_kwargs):
            captured_users.append(user_prompt)
            if 'global-outline.md' in user_prompt:
                return '# Global Outline\n\n## 核心想法\n- 定制设定\n\n## 主角成长弧线\n- 顾昭被迫从最弱处境里找活路。\n\n## 世界钩子\n- 看见缺陷的人，会先被世界盯上。\n'
            if 'world.md' in user_prompt:
                return '# World\n\n## 世界概况\n- 武魂世界把缺陷伪装成等级秩序。\n\n## 时代与地域\n- 故事开在宗门与家族共治的边城。\n\n## 社会结构\n- 强者垄断评价权。\n\n## 资源与生产\n- 武魂资源按出身和评等分层流动。\n\n## 力量体系\n- 武魂既有等级，也有隐藏缺陷与演化路线。\n\n## 主要势力\n- 宗门、韩家、黑市。\n\n## 核心矛盾\n- 弱者被迫接受他人定义。\n\n## 核心约束\n- 主角的能力一旦暴露就会被盯死。\n'
            if 'plot_blueprint.md' in user_prompt:
                return '# Plot Blueprint\n\n## Opening\n- 顾昭在公开考核中被当众羞辱。\n\n## Midpoint\n- 他第一次靠缺陷视界拆穿对手。\n\n## Finale\n- 他赢下第一场翻身仗，却被更强势力注意到。\n\n## Volume 01 Opening Conflict\n- 最弱武魂标签把他钉死在最底层。\n\n## Volume 01 Midpoint Shift\n- 他发现自己看到的不是破绽，而是武魂真实缺陷。\n\n## Volume 01 Final Hook\n- 真正的大人物开始关注这份异常。\n'
            if 'volume-01.md' in user_prompt:
                return '# Volume 01\n\n## 本卷定位\n- 先让主角用金手指换来第一次可见胜利。\n\n## 本卷主线目标\n- 证明最弱武魂也能逆着评价体系撕开口子。\n\n## 核心冲突\n- 最弱武魂标签\n- 金手指暴露风险\n\n## 关键阶段\n- 受辱\n- 试用能力\n- 反制成功\n- 被更强者注意\n\n## 卷一起点事件\n- 顾昭在宗门考核上被踩进泥里。\n\n## 卷一中段变化\n- 他确认自己看到的是武魂缺陷路线。\n\n## 卷一卷末钩子\n- 黑市和宗门都开始查他。\n\n## 卷末状态\n- 他赢来第一步名声，也失去低调空间。\n'
            if 'characters.yml' in user_prompt:
                return 'characters:\n  - id: hero\n    name: 顾昭\n    role: protagonist\n    faction: 无\n    goal: 从最弱武魂的评价里翻身\n    flaw: 太想证明自己\n    worldview: 不接受别人替自己定义上限\n    background: 出身普通支脉，从小被看成无望之人\n    current_status: 还在最底层挣扎\n    skills:\n      - 观察破绽\n      - 快速判断\n    resources:\n      - 少量样本\n    relations: []\n  - id: ally-custom\n    name: 沈衡\n    role: supporting\n    faction: 宗门边缘\n    goal: 保住家族最后的立足点\n    flaw: 先求稳\n    worldview: 先活下来，再谈翻盘\n    background: 在宗门边缘长期自保\n    current_status: 试图暗中观察主角\n    skills:\n      - 联络\n      - 试探\n    resources:\n      - 家族旧关系\n    relations: []\n'
            return 'cheats:\n  - id: martial-eye\n    owner: hero\n    name: 缺陷视界\n    source: 残缺武魂与古碑共鸣后觉醒\n    type: insight\n    rules:\n      - 能看到别人武魂缺陷与演化路线\n      - 只能看出破绽，不能代替修炼\n    cost: 每次深看都会透支精神并引来怀疑\n    current_use: 卷一用来破解天才与强敌的表面优势\n'

        with patch.object(cli, 'generate_text', side_effect=fake_generate_text):
            payload, llm_used, _note = cli._generate_idea_outline(
                paths,
                cfg,
                idea='一个少年在人人都有武魂的世界里觉醒出最弱武魂，却能看到别人武魂的缺陷与演化路线。',
                genre='玄幻',
                tone='热血成长',
                target_volumes=4,
            )

        self.assertTrue(llm_used)
        self.assertTrue(any('Existing cheats YAML' in prompt for prompt in captured_users))
        cheats = payload['cheats']['cheats']
        self.assertGreaterEqual(len(cheats), 1)
        self.assertEqual(cheats[0]['id'], 'martial-eye')
        self.assertEqual(cheats[0]['name'], '缺陷视界')
        self.assertIn('武魂缺陷', ''.join(cheats[0].get('rules', [])))

    def test_generate_idea_outline_uses_split_text_calls(self):
        paths = self._init_project('idea-split-recovery')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        def fake_generate_text(_cfg, *, user_prompt, **_kwargs):
            section_responses = {
                '## 核心想法': '## 核心想法\n- 武魂残缺少年借观测能力逆推强者路径\n',
                '## 主角成长弧线': '## 主角成长弧线\n- 从被轻视者走向敢于反杀命运的人\n',
                '## 世界钩子': '## 世界钩子\n- 人人修武魂，但真正决定胜负的是看不见的缺陷与代价\n',
                '## 世界概况': '## 世界概况\n- 这是一个武魂等级决定地位的世界。\n',
                '## 时代与地域': '## 时代与地域\n- 故事发生在武魂都市时代。\n',
                '## 社会结构': '## 社会结构\n- 家族、宗门与官方共同维持秩序。\n',
                '## 资源与生产': '## 资源与生产\n- 武魂资源决定修炼速度。\n',
                '## 力量体系': '## 力量体系\n- 武魂并非只有等级，还有缺陷与演化路线。\n',
                '## 主要势力': '## 主要势力\n- 宗门、家族、黑市。\n',
                '## 核心矛盾': '## 核心矛盾\n- 最弱武魂者被系统性压制。\n',
                '## 核心约束': '## 核心约束\n- 主角的能力一旦暴露就会被围猎。\n',
                '## Opening': '## Opening\n- 主角因最弱武魂被逼到退无可退。\n',
                '## Midpoint': '## Midpoint\n- 第一次利用观测能力实现反制。\n',
                '## Finale': '## Finale\n- 赢下阶段胜利后被更高层势力盯上。\n',
                '## Volume 01 Opening Conflict': '## Volume 01 Opening Conflict\n- 宗门考核当众受辱。\n',
                '## Volume 01 Midpoint Shift': '## Volume 01 Midpoint Shift\n- 发现自己看到的是武魂缺陷而非普通破绽。\n',
                '## Volume 01 Final Hook': '## Volume 01 Final Hook\n- 真正的天才和大势力开始注意到他。\n',
                '## 本卷定位': '## 本卷定位\n- 卷一起盘先立住武魂世界规则与主角弱势处境。\n',
                '## 本卷主线目标': '## 本卷主线目标\n- 拿到能改变评价与处境的第一次胜利。\n',
                '## 核心冲突': '## 核心冲突\n- 被最弱武魂标签压制\n- 能力一旦暴露就会招来觊觎\n',
                '## 关键阶段': '## 关键阶段\n- 受辱入局\n- 第一次观察破绽\n- 反制成功\n- 更大势力入场\n',
                '## 卷一起点事件': '## 卷一起点事件\n- 宗门考核当众受辱。\n',
                '## 卷一中段变化': '## 卷一中段变化\n- 发现自己看到的是武魂缺陷而非普通破绽。\n',
                '## 卷一卷末钩子': '## 卷一卷末钩子\n- 真正的天才和大势力开始注意到他。\n',
                '## 卷末状态': '## 卷末状态\n- 主角脱离最底层评价，但也失去低调空间。\n',
            }
            for heading, response in section_responses.items():
                if f'Now write only the section `{heading}`' in user_prompt:
                    return response
            if 'characters.yml' in user_prompt:
                return 'characters:\n  - id: hero\n    name: 顾昭\n    role: protagonist\n    faction: 无\n    goal: 先摆脱废武魂标签，再一步步改写命运\n    flaw: 太想证明自己，容易在关键处冒险过头\n    worldview: 不接受别人替自己定义上限\n    background: 出身普通支脉，从小被当成无法翻身的人\n    current_status: 还在最底层挣扎\n    skills:\n      - 观测破绽\n      - 快速判断\n    resources:\n      - 少量观察样本\n    relations: []\n  - id: ally-01\n    name: 林霜\n    role: supporting\n    faction: 宗门外门\n    goal: 保住师门名额\n    flaw: 先求稳\n    worldview: 先活下来再谈翻盘\n    background: 长期在宗门边缘求生\n    current_status: 表面冷淡但在暗中观察主角\n    skills:\n      - 情报\n      - 试探\n    resources:\n      - 内门消息\n    relations: []\n  - id: rival-01\n    name: 韩烈\n    role: antagonist\n    faction: 韩家\n    goal: 踩死所有可能威胁自己的人\n    flaw: 过度自信\n    worldview: 弱者不配拥有资源\n    background: 天赋优越的家族子弟\n    current_status: 把主角当成取乐对象\n    skills:\n      - 压制\n      - 挑衅\n    resources:\n      - 家族支持\n    relations: []\n  - id: swing-01\n    name: 许观\n    role: supporting\n    faction: 黑市\n    goal: 寻找最值得下注的一方\n    flaw: 立场不稳\n    worldview: 立场取决于收益变化\n    background: 常年游走灰色地带\n    current_status: 在各方之间摇摆\n    skills:\n      - 交易\n      - 放风\n    resources:\n      - 黑市关系\n    relations: []\n'
            return 'cheats:\n  - id: martial-eye\n    owner: hero\n    name: 缺陷视界\n    source: 残缺武魂在古碑照映下异变\n    type: insight\n    rules:\n      - 能看到别人武魂缺陷与演化路线\n      - 只能给出方向，不能代替修炼\n    cost: 每次深看都会透支精神并增加暴露风险\n    current_use: 卷一先用来拆穿天才与强敌的表面优势\n'
        with patch.object(cli, 'generate_text', side_effect=fake_generate_text):
            payload, llm_used, note = cli._generate_idea_outline(
                paths,
                cfg,
                idea='一个少年在人人都有武魂的世界里觉醒出最弱武魂，却能看到别人武魂的缺陷与演化路线。',
                genre='玄幻',
                tone='热血成长',
                target_volumes=4,
            )

        self.assertTrue(llm_used)
        self.assertIn('split text calls', note)
        self.assertIn('武魂', payload['world_md'])
        self.assertEqual(payload['characters']['characters'][0]['name'], '顾昭')
        self.assertEqual(payload['cheats']['cheats'][0]['name'], '缺陷视界')

    def test_generate_idea_outline_repairs_truncated_volume_outline(self):
        paths = self._init_project('idea-volume-repair')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        def fake_generate_text(_cfg, *, user_prompt, **_kwargs):
            if 'Now write only the section `## 关键阶段`' in user_prompt and 'Current partial text' not in user_prompt:
                return '## 关键阶段\n- 受辱入局\n- 第一次观察破绽'
            if 'Continue the same text from where you stopped.' in user_prompt:
                return '\n- 反制成功\n- 更大势力入场\n'
            section_responses = {
                '## 核心想法': '## 核心想法\n- 武魂残缺少年借观测能力逆推强者路径\n',
                '## 主角成长弧线': '## 主角成长弧线\n- 从被轻视者走向敢于反杀命运的人\n',
                '## 世界钩子': '## 世界钩子\n- 人人修武魂，但真正决定胜负的是看不见的缺陷与代价\n',
                '## 世界概况': '## 世界概况\n- 这是一个武魂等级决定地位的世界。\n',
                '## 时代与地域': '## 时代与地域\n- 故事发生在武魂都市时代。\n',
                '## 社会结构': '## 社会结构\n- 家族、宗门与官方共同维持秩序。\n',
                '## 资源与生产': '## 资源与生产\n- 武魂资源决定修炼速度。\n',
                '## 力量体系': '## 力量体系\n- 武魂并非只有等级，还有缺陷与演化路线。\n',
                '## 主要势力': '## 主要势力\n- 宗门、家族、黑市。\n',
                '## 核心矛盾': '## 核心矛盾\n- 最弱武魂者被系统性压制。\n',
                '## 核心约束': '## 核心约束\n- 主角的能力一旦暴露就会被围猎。\n',
                '## Opening': '## Opening\n- 主角因最弱武魂被逼到退无可退。\n',
                '## Midpoint': '## Midpoint\n- 第一次利用观测能力实现反制。\n',
                '## Finale': '## Finale\n- 赢下阶段胜利后被更高层势力盯上。\n',
                '## Volume 01 Opening Conflict': '## Volume 01 Opening Conflict\n- 宗门考核当众受辱。\n',
                '## Volume 01 Midpoint Shift': '## Volume 01 Midpoint Shift\n- 发现自己看到的是武魂缺陷而非普通破绽。\n',
                '## Volume 01 Final Hook': '## Volume 01 Final Hook\n- 真正的天才和大势力开始注意到他。\n',
                '## 本卷定位': '## 本卷定位\n- 卷一起盘先立住武魂世界规则与主角弱势处境。\n',
                '## 本卷主线目标': '## 本卷主线目标\n- 拿到能改变评价与处境的第一次胜利。\n',
                '## 核心冲突': '## 核心冲突\n- 被最弱武魂标签压制\n- 能力一旦暴露就会招来觊觎\n',
                '## 卷一起点事件': '## 卷一起点事件\n- 宗门考核当众受辱。\n',
                '## 卷一中段变化': '## 卷一中段变化\n- 发现自己看到的是武魂缺陷而非普通破绽。\n',
                '## 卷一卷末钩子': '## 卷一卷末钩子\n- 真正的天才和大势力开始注意到他。\n',
                '## 卷末状态': '## 卷末状态\n- 主角脱离最底层评价，但也失去低调空间。\n',
            }
            for heading, response in section_responses.items():
                if f'Now write only the section `{heading}`' in user_prompt:
                    return response
            if 'characters.yml' in user_prompt:
                return 'characters:\n  - id: hero\n    name: 顾昭\n    role: protagonist\n    faction: 无\n    goal: 先摆脱废武魂标签，再一步步改写命运\n    flaw: 太想证明自己，容易在关键处冒险过头\n    worldview: 不接受别人替自己定义上限\n    background: 出身普通支脉，从小被当成无法翻身的人\n    current_status: 还在最底层挣扎\n    skills:\n      - 观测破绽\n      - 快速判断\n    resources:\n      - 少量观察样本\n    relations: []\n  - id: ally-01\n    name: 林霜\n    role: supporting\n    faction: 宗门外门\n    goal: 保住师门名额\n    flaw: 先求稳\n    worldview: 先活下来再谈翻盘\n    background: 长期在宗门边缘求生\n    current_status: 表面冷淡但在暗中观察主角\n    skills:\n      - 情报\n      - 试探\n    resources:\n      - 内门消息\n    relations: []\n  - id: rival-01\n    name: 韩烈\n    role: antagonist\n    faction: 韩家\n    goal: 踩死所有可能威胁自己的人\n    flaw: 过度自信\n    worldview: 弱者不配拥有资源\n    background: 天赋优越的家族子弟\n    current_status: 把主角当成取乐对象\n    skills:\n      - 压制\n      - 挑衅\n    resources:\n      - 家族支持\n    relations: []\n  - id: swing-01\n    name: 许观\n    role: supporting\n    faction: 黑市\n    goal: 寻找最值得下注的一方\n    flaw: 立场不稳\n    worldview: 立场取决于收益变化\n    background: 常年游走灰色地带\n    current_status: 在各方之间摇摆\n    skills:\n      - 交易\n      - 放风\n    resources:\n      - 黑市关系\n    relations: []\n'
            return 'cheats:\n  - id: martial-eye\n    owner: hero\n    name: 缺陷视界\n    source: 残缺武魂在古碑照映下异变\n    type: insight\n    rules:\n      - 能看到别人武魂缺陷与演化路线\n      - 只能给出方向，不能代替修炼\n    cost: 每次深看都会透支精神并增加暴露风险\n    current_use: 卷一先用来拆穿天才与强敌的表面优势\n'
        with patch.object(cli, 'generate_text', side_effect=fake_generate_text):
            payload, llm_used, note = cli._generate_idea_outline(
                paths,
                cfg,
                idea='一个少年在人人都有武魂的世界里觉醒出最弱武魂，却能看到别人武魂的缺陷与演化路线。',
                genre='玄幻',
                tone='热血成长',
                target_volumes=4,
            )

        self.assertTrue(llm_used)
        self.assertIn('split text calls', note)
        self.assertIn('## 卷末状态', payload['volume_01'])
        self.assertIn('## 卷一卷末钩子', payload['volume_01'])

    def test_generate_idea_outline_repairs_truncated_world_tail(self):
        paths = self._init_project('idea-world-tail-repair')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        def fake_generate_text(_cfg, *, user_prompt, **_kwargs):
            if (
                'Now write only the section `## 核心约束`' in user_prompt
                and 'Current partial text' not in user_prompt
                and 'appears cut off near the end' not in user_prompt
            ):
                return '## 核心约束\n- 主角的能力一旦暴露就会被围'
            if 'Continue the same text from where you stopped.' in user_prompt or 'appears cut off near the end' in user_prompt:
                return '猎，而且越往后越难隐藏。\n'
            section_responses = {
                '## 核心想法': '## 核心想法\n- 武魂残缺少年借观测能力逆推强者路径\n',
                '## 主角成长弧线': '## 主角成长弧线\n- 从被轻视者走向敢于反杀命运的人\n',
                '## 世界钩子': '## 世界钩子\n- 人人修武魂，但真正决定胜负的是看不见的缺陷与代价\n',
                '## 世界概况': '## 世界概况\n- 这是一个武魂等级决定地位的世界。\n',
                '## 时代与地域': '## 时代与地域\n- 故事发生在武魂都市时代。\n',
                '## 社会结构': '## 社会结构\n- 家族、宗门与官方共同维持秩序。\n',
                '## 资源与生产': '## 资源与生产\n- 武魂资源决定修炼速度。\n',
                '## 力量体系': '## 力量体系\n- 武魂并非只有等级，还有缺陷与演化路线。\n',
                '## 主要势力': '## 主要势力\n- 宗门、家族、黑市。\n',
                '## 核心矛盾': '## 核心矛盾\n- 最弱武魂者被系统性压制。\n',
                '## Opening': '## Opening\n- 主角因最弱武魂被逼到退无可退。\n',
                '## Midpoint': '## Midpoint\n- 第一次利用观测能力实现反制。\n',
                '## Finale': '## Finale\n- 赢下阶段胜利后被更高层势力盯上。\n',
                '## Volume 01 Opening Conflict': '## Volume 01 Opening Conflict\n- 宗门考核当众受辱。\n',
                '## Volume 01 Midpoint Shift': '## Volume 01 Midpoint Shift\n- 发现自己看到的是武魂缺陷而非普通破绽。\n',
                '## Volume 01 Final Hook': '## Volume 01 Final Hook\n- 真正的天才和大势力开始注意到他。\n',
                '## 本卷定位': '## 本卷定位\n- 卷一起盘先立住武魂世界规则与主角弱势处境。\n',
                '## 本卷主线目标': '## 本卷主线目标\n- 拿到能改变评价与处境的第一次胜利。\n',
                '## 核心冲突': '## 核心冲突\n- 被最弱武魂标签压制\n- 能力一旦暴露就会招来觊觎\n',
                '## 关键阶段': '## 关键阶段\n- 受辱入局\n- 第一次观察破绽\n- 反制成功\n- 更大势力入场\n',
                '## 卷一起点事件': '## 卷一起点事件\n- 宗门考核当众受辱。\n',
                '## 卷一中段变化': '## 卷一中段变化\n- 发现自己看到的是武魂缺陷而非普通破绽。\n',
                '## 卷一卷末钩子': '## 卷一卷末钩子\n- 真正的天才和大势力开始注意到他。\n',
                '## 卷末状态': '## 卷末状态\n- 主角脱离最底层评价，但也失去低调空间。\n',
            }
            for heading, response in section_responses.items():
                if f'Now write only the section `{heading}`' in user_prompt:
                    return response
            if 'characters.yml' in user_prompt:
                return 'characters:\n  - id: hero\n    name: 顾昭\n    role: protagonist\n    faction: 无\n    goal: 先摆脱废武魂标签，再一步步改写命运\n    flaw: 太想证明自己，容易在关键处冒险过头\n    worldview: 不接受别人替自己定义上限\n    background: 出身普通支脉，从小被当成无法翻身的人\n    current_status: 还在最底层挣扎\n    skills:\n      - 观测破绽\n      - 快速判断\n    resources:\n      - 少量观察样本\n    relations: []\n  - id: ally-01\n    name: 林霜\n    role: supporting\n    faction: 宗门外门\n    goal: 保住师门名额\n    flaw: 先求稳\n    worldview: 先活下来再谈翻盘\n    background: 长期在宗门边缘求生\n    current_status: 表面冷淡但在暗中观察主角\n    skills:\n      - 情报\n      - 试探\n    resources:\n      - 内门消息\n    relations: []\n  - id: rival-01\n    name: 韩烈\n    role: antagonist\n    faction: 韩家\n    goal: 踩死所有可能威胁自己的人\n    flaw: 过度自信\n    worldview: 弱者不配拥有资源\n    background: 天赋优越的家族子弟\n    current_status: 把主角当成取乐对象\n    skills:\n      - 压制\n      - 挑衅\n    resources:\n      - 家族支持\n    relations: []\n  - id: swing-01\n    name: 许观\n    role: supporting\n    faction: 黑市\n    goal: 寻找最值得下注的一方\n    flaw: 立场不稳\n    worldview: 立场取决于收益变化\n    background: 常年游走灰色地带\n    current_status: 在各方之间摇摆\n    skills:\n      - 交易\n      - 放风\n    resources:\n      - 黑市关系\n    relations: []\n'
            return 'cheats:\n  - id: martial-eye\n    owner: hero\n    name: 缺陷视界\n    source: 残缺武魂在古碑照映下异变\n    type: insight\n    rules:\n      - 能看到别人武魂缺陷与演化路线\n      - 只能给出方向，不能代替修炼\n    cost: 每次深看都会透支精神并增加暴露风险\n    current_use: 卷一先用来拆穿天才与强敌的表面优势\n'
        with patch.object(cli, 'generate_text', side_effect=fake_generate_text):
            payload, llm_used, note = cli._generate_idea_outline(
                paths,
                cfg,
                idea='一个少年在人人都有武魂的世界里觉醒出最弱武魂，却能看到别人武魂的缺陷与演化路线。',
                genre='玄幻',
                tone='热血成长',
                target_volumes=4,
            )

        self.assertTrue(llm_used)
        self.assertIn('split text calls', note)
        self.assertIn('越往后越难隐藏。', payload['world_md'])

    def test_generate_idea_outline_repairs_truncated_volume_quote_tail(self):
        paths = self._init_project('idea-volume-quote-tail-repair')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        def fake_generate_text(_cfg, *, user_prompt, **_kwargs):
            if 'Now write only the section `## 卷末状态`' in user_prompt and 'Current partial text' not in user_prompt:
                return '## 卷末状态\n- test\n\n## 本卷金句\n\n> "废物的好处是没人对你有期待'
            if 'Continue the same text from where you stopped.' in user_prompt:
                return '\n> 但我偏要让他们记住我的名字。"\n'
            section_responses = {
                '## 核心想法': '## 核心想法\n- test\n',
                '## 主角成长弧线': '## 主角成长弧线\n- test\n',
                '## 世界钩子': '## 世界钩子\n- test\n',
                '## 世界概况': '## 世界概况\n- test\n',
                '## 时代与地域': '## 时代与地域\n- test\n',
                '## 社会结构': '## 社会结构\n- test\n',
                '## 资源与生产': '## 资源与生产\n- test\n',
                '## 力量体系': '## 力量体系\n- test\n',
                '## 主要势力': '## 主要势力\n- test\n',
                '## 核心矛盾': '## 核心矛盾\n- test\n',
                '## 核心约束': '## 核心约束\n- test\n',
                '## Opening': '## Opening\n- test\n',
                '## Midpoint': '## Midpoint\n- test\n',
                '## Finale': '## Finale\n- test\n',
                '## Volume 01 Opening Conflict': '## Volume 01 Opening Conflict\n- test\n',
                '## Volume 01 Midpoint Shift': '## Volume 01 Midpoint Shift\n- test\n',
                '## Volume 01 Final Hook': '## Volume 01 Final Hook\n- test\n',
                '## 本卷定位': '## 本卷定位\n- test\n',
                '## 本卷主线目标': '## 本卷主线目标\n- test\n',
                '## 核心冲突': '## 核心冲突\n- test\n',
                '## 关键阶段': '## 关键阶段\n- test\n',
                '## 卷一起点事件': '## 卷一起点事件\n- test\n',
                '## 卷一中段变化': '## 卷一中段变化\n- test\n',
                '## 卷一卷末钩子': '## 卷一卷末钩子\n- test\n',
            }
            for heading, response in section_responses.items():
                if f'Now write only the section `{heading}`' in user_prompt:
                    return response
            if 'character:' in user_prompt or 'characters.yml' in user_prompt:
                return 'character:\n  id: hero\n  name: 顾昭\n  role: protagonist\n  faction: 外门\n  goal: test\n  flaw: test\n  worldview: test\n  background: test\n  current_status: test\n  skills:\n    - test\n  resources:\n    - test\n  relations: []\n'
            return 'cheats:\n  - id: martial-eye\n    owner: hero\n    name: 缺陷视界\n    source: test\n    type: insight\n    rules:\n      - test\n    cost: test\n    current_use: test\n'
        with patch.object(cli, 'generate_text', side_effect=fake_generate_text):
            payload, llm_used, note = cli._generate_idea_outline(
                paths,
                cfg,
                idea='一个普通少年觉醒出最弱武魂。',
                genre='玄幻',
                tone='热血成长',
                target_volumes=4,
            )

        self.assertTrue(llm_used)
        self.assertIn('本卷金句', payload['volume_01'])
        self.assertIn('但我偏要让他们记住我的名字', payload['volume_01'])

    def test_try_generate_partial_json_can_continue_truncated_json(self):
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        responses = [
            '{"protagonist_name":"顾昭","supporting_characters":[{"id":"ally-01","name":"林霜"}',
            ',{"id":"rival-01","name":"韩烈"},{"id":"swing-01","name":"许观"}]}',
        ]
        with patch.object(cli, 'generate_text', side_effect=responses):
            data = cli._try_generate_partial_json(
                cfg,
                system_prompt='Return JSON only.',
                user_prompt='Return protagonist_name and supporting_characters.',
                max_tokens=1200,
                timeout_seconds=120,
            )
        self.assertEqual(data['protagonist_name'], '顾昭')
        self.assertEqual(len(data['supporting_characters']), 3)

    def test_generate_chapter_content_marks_fallback(self):
        paths = self._init_project('write-book')
        save_config(paths.config_file, default_config())
        plan = {
            'chapter': 1,
            'title': 'Fallback Title',
            'story_unit_id': 'v01-s01',
            'goal': 'Hold the opening conflict',
            'summary': 'The chapter should introduce pressure and a first decision.',
            'done_when': 'The hero secures a first foothold.',
            'opening_state': 'The hero has nothing.',
            'ending_state': 'The hero gains a small leverage point.',
            'hook': 'A bigger conflict is revealed.',
            'scenes': [],
        }
        content, meta = cli._generate_chapter_content(paths, default_config(), 1, plan, fast=False, minimal=False, no_rag=True)
        self.assertTrue(meta['fallback_used'])
        self.assertFalse(meta['llm_used'])
        self.assertTrue(content.strip())

    def test_write_does_not_persist_failed_completion_output(self):
        paths = self._init_project('write-reject-truncated')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        save_config(paths.config_file, cfg)
        cli._dump_yaml(
            paths.outline / 'volume-01-chapters.yml',
            {
                'chapters': [
                    {
                        'chapter': 1,
                        'title': '第一章',
                        'story_unit_id': 'v01-s01',
                        'goal': 'test',
                        'summary': 'test',
                        'done_when': 'test',
                        'opening_state': 'test',
                        'ending_state': 'test',
                        'hook': 'test',
                        'scenes': [{'id': 'c001-s1', 'purpose': 'test'}],
                    }
                ]
            },
        )

        failed_meta = {
            'llm_used': True,
            'llm_continued': False,
            'fallback_used': False,
            'rag_used': True,
            'completion': {
                'passed': False,
                'truncated': True,
                'length_ok': False,
                'done_when': {'ok': False},
                'hook': {'ok': False},
                'scene_coverage': {'covered': 0, 'total': 1},
            },
        }
        better_meta = dict(failed_meta)
        better_meta['rag_used'] = False

        with patch.object(cli, '_generate_chapter_content', side_effect=[('# 第一章\n\n截断内容', failed_meta), ('# 第一章\n\n还是不完整', better_meta)]):
            rc = cli._handle_write(argparse.Namespace(range='1', fast=False, minimal=False, dry_run=False, no_rag=False))

        self.assertEqual(rc, 1)
        self.assertFalse((paths.chapters / '第001章.md').exists())

    def test_write_repairs_failed_completion_before_rejecting_chapter(self):
        paths = self._init_project('write-repair-completion')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        save_config(paths.config_file, cfg)
        cli._dump_yaml(
            paths.outline / 'volume-01-chapters.yml',
            {
                'chapters': [
                    {
                        'chapter': 1,
                        'title': 'chapter one',
                        'story_unit_id': 'v01-s01',
                        'goal': 'test',
                        'summary': 'test',
                        'done_when': 'test',
                        'opening_state': 'test',
                        'ending_state': 'test',
                        'hook': 'test',
                        'scenes': [{'id': 'c001-s1', 'purpose': 'test'}],
                    }
                ]
            },
        )

        failed_meta = {
            'llm_used': True,
            'llm_continued': False,
            'fallback_used': False,
            'rag_used': True,
            'completion': {
                'passed': False,
                'truncated': False,
                'length_ok': True,
                'actual_length': 1800,
                'min_length': 1600,
                'max_length': 2800,
                'done_when': {'ok': False},
                'hook': {'ok': False},
                'scene_coverage': {'covered': 0, 'total': 1},
            },
        }
        repaired_report = {
            'passed': True,
            'truncated': False,
            'length_ok': True,
            'actual_length': 2200,
            'min_length': 1600,
            'max_length': 2800,
            'done_when': {'ok': True},
            'hook': {'ok': True},
            'scene_coverage': {'covered': 1, 'total': 1},
        }

        with (
            patch.object(cli, '_generate_chapter_content', return_value=('# chapter one\n\nbody', failed_meta)),
            patch.object(cli, '_repair_failed_chapter_completion', return_value=('# chapter one\n\nbody\n\nfixed ending', repaired_report)),
        ):
            rc = cli._handle_write(argparse.Namespace(range='1', fast=False, minimal=False, dry_run=False, no_rag=False, skip_existing=False))

        self.assertEqual(rc, 0)
        self.assertTrue((paths.chapters / cli._chapter_filename(1)).exists())

    def test_write_skip_existing_keeps_generated_chapter_untouched(self):
        paths = self._init_project('write-skip-existing')
        cli._dump_yaml(
            paths.outline / 'volume-01-chapters.yml',
            {
                'chapters': [
                    {
                        'chapter': 1,
                        'title': '第一章',
                        'story_unit_id': 'v01-s01',
                        'goal': 'test',
                        'summary': 'test',
                        'done_when': 'test',
                        'opening_state': 'test',
                        'ending_state': 'test',
                        'hook': 'test',
                        'scenes': [{'id': 'c001-s1', 'purpose': 'test'}],
                    }
                ]
            },
        )
        existing = '# 第一章\n\n已有正文。\n'
        out_file = paths.chapters / '第001章.md'
        out_file.write_text(existing, encoding='utf-8')

        with patch.object(cli, '_generate_chapter_content', side_effect=AssertionError('should not regenerate existing chapter')):
            rc = cli._handle_write(argparse.Namespace(range='1', fast=False, minimal=False, dry_run=False, no_rag=False, skip_existing=True))

        self.assertEqual(rc, 0)
        self.assertEqual(out_file.read_text(encoding='utf-8'), existing)

    def test_plan_chapters_rejects_incomplete_bulk_output_and_recovers_via_split(self):
        paths = self._init_project('plan-chapters-split-recovery')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        save_config(paths.config_file, cfg)
        cli._dump_yaml(
            paths.outline / 'volume-01-stories.yml',
            {
                'stories': [
                    {
                        'id': 'v01-s01',
                        'title': '受辱入局',
                        'goal': '拿到第一条线索',
                        'purpose': '把主角真正卷入局中',
                        'conflicts': ['最弱标签压制'],
                        'entry_state': '主角还没有立足点',
                        'exit_state': '主角拿到第一条线索',
                        'key_turn': '更大的势力浮出水面',
                        'focus_characters': ['顾昭'],
                        'estimate_chapters': '2-3',
                    },
                    {
                        'id': 'v01-s02',
                        'title': '第一次试探',
                        'goal': '确认能力有效',
                        'purpose': '让主角第一次主动试探',
                        'conflicts': ['试探失败就会送命'],
                        'entry_state': '主角有了线索但还不敢押上全部',
                        'exit_state': '主角确认能力有效',
                        'key_turn': '对手开始反查他',
                        'focus_characters': ['顾昭'],
                        'estimate_chapters': '2-3',
                    },
                ]
            },
        )

        responses = [
            'chapters:\n  - chapter: 1\n    title: 受辱入局·起手\n    story_unit_id: v01-s01\n    goal: test\n    strand: quest\n    summary: test\n    done_when: test\n    opening_state: test\n    ending_state: test\n    hook: test\n    focus_characters:\n      - 顾昭\n    focus_conflicts:\n      - 最弱标签压制\n    twist: test\n    target_words: 2600\n    style_notes: test\n    scenes:\n      - id: s01-01\n        purpose: test\n        must_happen:\n          - test\n        conflict: test\n        target_words: 700\n        end_state: test\n      - id: s01-02\n        purpose: test\n        must_happen:\n          - test\n        conflict: test\n        target_words: 900\n        end_state: test\n      - id: s01-03\n        purpose: test\n        must_happen:\n          - test\n        conflict: test\n        target_words: 1000\n        end_state: test\n',
            'chapter:\n  chapter: 1\n  title: 受辱入局·起手\n  story_unit_id: v01-s01\n  goal: test\n  strand: quest\n  summary: test\n  done_when: test\n  opening_state: test\n  ending_state: test\n  hook: test\n  focus_characters:\n    - 顾昭\n  focus_conflicts:\n    - 最弱标签压制\n  twist: test\n  target_words: 2600\n  style_notes: test\n  scenes:\n    - id: s01-01\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 700\n      end_state: test\n    - id: s01-02\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 900\n      end_state: test\n    - id: s01-03\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 1000\n      end_state: test\n',
            'chapter:\n  chapter: 2\n  title: 受辱入局·逼压\n  story_unit_id: v01-s01\n  goal: test\n  strand: quest\n  summary: test\n  done_when: test\n  opening_state: test\n  ending_state: test\n  hook: test\n  focus_characters:\n    - 顾昭\n  focus_conflicts:\n    - 最弱标签压制\n  twist: test\n  target_words: 2600\n  style_notes: test\n  scenes:\n    - id: s02-01\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 700\n      end_state: test\n    - id: s02-02\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 900\n      end_state: test\n    - id: s02-03\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 1000\n      end_state: test\n',
            'chapter:\n  chapter: 3\n  title: 第一次试探·起手\n  story_unit_id: v01-s02\n  goal: test\n  strand: quest\n  summary: test\n  done_when: test\n  opening_state: test\n  ending_state: test\n  hook: test\n  focus_characters:\n    - 顾昭\n  focus_conflicts:\n    - 试探失败就会送命\n  twist: test\n  target_words: 2600\n  style_notes: test\n  scenes:\n    - id: s03-01\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 700\n      end_state: test\n    - id: s03-02\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 900\n      end_state: test\n    - id: s03-03\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 1000\n      end_state: test\n',
            'chapter:\n  chapter: 4\n  title: 第一次试探·逼压\n  story_unit_id: v01-s02\n  goal: test\n  strand: quest\n  summary: test\n  done_when: test\n  opening_state: test\n  ending_state: test\n  hook: test\n  focus_characters:\n    - 顾昭\n  focus_conflicts:\n    - 试探失败就会送命\n  twist: test\n  target_words: 2600\n  style_notes: test\n  scenes:\n    - id: s04-01\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 700\n      end_state: test\n    - id: s04-02\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 900\n      end_state: test\n    - id: s04-03\n      purpose: test\n      must_happen:\n        - test\n      conflict: test\n      target_words: 1000\n      end_state: test\n',
        ]
        with patch.object(cli, 'generate_text', side_effect=responses):
            rc = cli._handle_plan_chapters(argparse.Namespace(range='1', overwrite=True))

        self.assertEqual(rc, 0)
        chapters = cli._load_yaml(paths.outline / 'volume-01-chapters.yml').get('chapters', [])
        self.assertEqual(len(chapters), 4)
        self.assertEqual(chapters[0]['story_unit_id'], 'v01-s01')
        self.assertEqual(chapters[1]['story_unit_id'], 'v01-s01')
        self.assertEqual(chapters[2]['story_unit_id'], 'v01-s02')
        self.assertEqual(chapters[3]['story_unit_id'], 'v01-s02')

    def test_plan_chapters_keeps_volume_numbering_stable_when_chapter_files_exist(self):
        paths = self._init_project('plan-chapters-stable-numbering')
        cfg = default_config()
        save_config(paths.config_file, cfg)
        (paths.chapters / '第001章.md').write_text('# 第001章\n', encoding='utf-8')
        (paths.chapters / '第002章.md').write_text('# 第002章\n', encoding='utf-8')
        cli._dump_yaml(
            paths.outline / 'volume-01-stories.yml',
            {
                'stories': [
                    {
                        'id': 'v01-s01',
                        'title': '受辱入局',
                        'goal': '拿到第一条线索',
                        'purpose': '把主角真正卷入局中',
                        'conflicts': ['最弱标签压制'],
                        'entry_state': '主角还没有立足点',
                        'exit_state': '主角拿到第一条线索',
                        'key_turn': '更大的势力浮出水面',
                        'focus_characters': ['顾昭'],
                        'estimate_chapters': '2-3',
                    }
                ]
            },
        )

        rc = cli._handle_plan_chapters(argparse.Namespace(range='1', overwrite=True))

        self.assertEqual(rc, 0)
        chapters = cli._load_yaml(paths.outline / 'volume-01-chapters.yml').get('chapters', [])
        self.assertTrue(chapters)
        self.assertEqual(chapters[0]['chapter'], 1)

    def test_plan_chapters_repairs_invalid_generated_chapters_individually(self):
        paths = self._init_project('plan-chapters-repair')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        save_config(paths.config_file, cfg)
        cli._dump_yaml(
            paths.outline / 'volume-01-stories.yml',
            {
                'stories': [
                    {
                        'id': 'v01-s01',
                        'title': '起势',
                        'goal': '建立前线秩序',
                        'purpose': '完成初始布局',
                        'conflicts': ['资源紧缺', '对手压制'],
                        'entry_state': '主角刚接手烂摊子',
                        'exit_state': '主角获得初步主动权',
                        'key_turn': '对手提前出招',
                        'focus_characters': ['林策'],
                        'estimate_chapters': '2',
                    }
                ]
            },
        )

        responses = [
            'chapters:\n'
            '  - chapter: 1\n'
            '    title: 第一章\n'
            '    story_unit_id: v01-s01\n'
            '    goal: 建立前线秩序\n'
            '    strand: quest\n'
            '    summary: TODO\n'
            '    done_when: 推进\n'
            '    opening_state: 开局被动\n'
            '    ending_state: 暂稳局面\n'
            '    hook: TODO\n'
            '    focus_characters:\n'
            '      - 林策\n'
            '    focus_conflicts:\n'
            '      - 资源紧缺\n'
            '    twist: 对手提前出招\n'
            '    target_words: 2600\n'
            '    style_notes: 稳扎稳打\n'
            '    scenes:\n'
            '      - id: s01\n'
            '        purpose: TODO\n'
            '        must_happen:\n'
            '          - test\n'
            '        conflict: 资源紧缺\n'
            '        target_words: 700\n'
            '        end_state: 暂时站稳\n',
            'chapter:\n'
            '  chapter: 1\n'
            '  title: 第一章·接手残局\n'
            '  story_unit_id: v01-s01\n'
            '  goal: 主角接手前线并确认首要矛盾\n'
            '  strand: quest\n'
            '  summary: 林策接手前线烂摊子，先厘清人手、粮道和对手动作，确定第一步必须稳住营地秩序。\n'
            '  done_when: 营地内部服从基本恢复，主角拿到第一份可执行的人手与物资清单。\n'
            '  opening_state: 前线秩序混乱，林策尚未建立威信。\n'
            '  ending_state: 林策取得最低限度的指挥权，但也暴露在对手视线里。\n'
            '  hook: 对手趁夜切断一条补给线，逼林策立刻反应。\n'
            '  focus_characters:\n'
            '    - 林策\n'
            '  focus_conflicts:\n'
            '    - 资源紧缺\n'
            '  twist: 原本中立的小头目突然倒向对手。\n'
            '  target_words: 2600\n'
            '  style_notes: 节奏扎实，突出执行细节与压力层层逼近。\n'
            '  scenes:\n'
            '    - id: c001-s1\n'
            '      purpose: 林策进入营地后先辨认最危险的失控点。\n'
            '      must_happen:\n'
            '        - 盘清营地最乱的环节\n'
            '      conflict: 众人不信任新来的指挥者。\n'
            '      target_words: 800\n'
            '      end_state: 林策锁定了最先要处理的人和事。\n'
            '    - id: c001-s2\n'
            '      purpose: 林策用一次果断处置建立最低限度威信。\n'
            '      must_happen:\n'
            '        - 处理闹事者\n'
            '      conflict: 旧班底试探林策底线。\n'
            '      target_words: 900\n'
            '      end_state: 营地表面恢复秩序。\n'
            '    - id: c001-s3\n'
            '      purpose: 林策确认真正的外部压力来自补给线危机。\n'
            '      must_happen:\n'
            '        - 收到补给线告急消息\n'
            '      conflict: 内部刚稳住，外部危机已到门前。\n'
            '      target_words: 900\n'
            '      end_state: 林策必须立刻转入下一章行动。\n',
            'chapter:\n'
            '  chapter: 2\n'
            '  title: 第二章·补给线告急\n'
            '  story_unit_id: v01-s01\n'
            '  goal: 主角确认并处理第一轮外部打击\n'
            '  strand: quest\n'
            '  summary: 林策带人核查补给线断点，确认对手并非试探而是要逼前线自乱阵脚。\n'
            '  done_when: 林策找出补给线问题来源，并定下反制顺序。\n'
            '  opening_state: 营地秩序勉强稳定，但外部危机升级。\n'
            '  ending_state: 林策准备展开主动反击。\n'
            '  hook: 一名关键运粮人失踪，让局势更复杂。\n'
            '  focus_characters:\n'
            '    - 林策\n'
            '  focus_conflicts:\n'
            '    - 对手压制\n'
            '  twist: 看似意外的断线其实有内应参与。\n'
            '  target_words: 2600\n'
            '  style_notes: 强调调查、判断与局势升级。\n'
            '  scenes:\n'
            '    - id: c002-s1\n'
            '      purpose: 林策核查断掉的补给点位。\n'
            '      must_happen:\n'
            '        - 检查损失\n'
            '      conflict: 线索零碎且真假难辨。\n'
            '      target_words: 800\n'
            '      end_state: 林策确认这不是普通事故。\n'
            '    - id: c002-s2\n'
            '      purpose: 林策逼问相关人，缩小怀疑范围。\n'
            '      must_happen:\n'
            '        - 审讯与比对口供\n'
            '      conflict: 内部有人试图掩盖真相。\n'
            '      target_words: 900\n'
            '      end_state: 林策锁定可疑内应。\n'
            '    - id: c002-s3\n'
            '      purpose: 林策定下下一步反制顺序并留下悬念。\n'
            '      must_happen:\n'
            '        - 部署反击\n'
            '      conflict: 时间太紧，必须边查边动。\n'
            '      target_words: 900\n'
            '      end_state: 反击即将展开。\n',
        ]

        with patch.object(cli, 'generate_text', side_effect=responses):
            rc = cli._handle_plan_chapters(argparse.Namespace(range='1', overwrite=True))

        self.assertEqual(rc, 0)
        chapters = cli._load_yaml(paths.outline / 'volume-01-chapters.yml').get('chapters', [])
        self.assertEqual(len(chapters), 2)
        self.assertNotIn('TODO', chapters[0]['summary'])
        self.assertGreaterEqual(len(chapters[0]['scenes']), 3)

    def test_normalize_scene_items_pads_short_scene_list_to_three(self):
        scenes = cli._normalize_scene_items(
            [{'id': 'only-1', 'purpose': '先处理最直接的营地危机', 'must_happen': ['稳定局势'], 'conflict': '众人不服', 'target_words': 800, 'end_state': '勉强稳住'}],
            chapter_no=1,
            target_words=2400,
            title='第一章',
            summary='主角接手残局',
            done_when='主角稳住营地秩序',
            opening_state='局势混乱',
            ending_state='初步站稳',
            hook='外部敌人开始施压',
        )
        self.assertEqual(len(scenes), 3)
        self.assertEqual(scenes[0]['id'], 'only-1')


class ScriptTests(unittest.TestCase):
    def test_run_from_idea_script_contains_progress_steps(self):
        script = (Path(__file__).resolve().parents[1] / 'scripts' / 'run_from_idea.ps1').read_text(encoding='utf-8')
        self.assertIn('Step $Index/$Total', script)
        self.assertIn('Writing chapter $i/$ChapterCount', script)
        self.assertIn('plan idea', script)


@unittest.skip('legacy step-based pipeline tests are replaced by command-batch pipeline tests')
class PipelineTests(CwdMixin, unittest.TestCase):
    def _init_project(self, name='pipeline-book'):
        paths = init_project(self.tmp_path, name, force=True)
        os.chdir(paths.root)
        return paths

    def test_pipeline_uses_high_max_tokens_for_agent_plan_and_records_completion(self):
        paths = self._init_project('pipeline-planner')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        save_config(paths.config_file, cfg)

        planner_calls = []

        def fake_generate_text(_cfg, **kwargs):
            planner_calls.append(kwargs)
            return json.dumps(
                {
                    'summary': 'Agent will run the full layered pipeline with resumable checkpoints.',
                    'volume_range': '1-2',
                    'write_range': '1-3',
                    'step_notes': {
                        'plan_idea': 'Turn the idea into the initial outline.',
                        'write': 'Generate the first three chapters.',
                    },
                },
                ensure_ascii=False,
            )

        executed = []

        def make_handler(step_id):
            def _handler(_args):
                executed.append(step_id)
                return 0
            return _handler

        stdout = io.StringIO()
        with (
            patch.object(cli, 'generate_text', side_effect=fake_generate_text),
            patch.object(cli, '_handle_config_check', side_effect=make_handler('config_check')),
            patch.object(cli, '_handle_setting_build', side_effect=make_handler('setting_build')),
            patch.object(cli, '_handle_validate_setting', side_effect=make_handler('validate_setting')),
            patch.object(cli, '_handle_plan_idea', side_effect=make_handler('plan_idea')),
            patch.object(cli, '_handle_plan_volumes', side_effect=make_handler('plan_volumes')),
            patch.object(cli, '_handle_plan_stories', side_effect=make_handler('plan_stories')),
            patch.object(cli, '_handle_plan_chapters', side_effect=make_handler('plan_chapters')),
            patch.object(cli, '_handle_plan_backfill', side_effect=make_handler('plan_backfill')),
            patch.object(cli, '_handle_validate_outline', side_effect=make_handler('validate_outline')),
            patch.object(cli, '_handle_setting_sync', side_effect=make_handler('setting_sync')),
            patch.object(cli, '_handle_rag_rebuild', side_effect=make_handler('rag_rebuild')),
            patch.object(cli, '_handle_write', side_effect=make_handler('write')),
            redirect_stdout(stdout),
        ):
            rc = cli._handle_pipeline(
                argparse.Namespace(
                    idea='A strategist builds a city-state through logistics instead of brute force.',
                    genre='xianxia',
                    tone='steady escalation',
                    style='institutional growth',
                    target_volumes=2,
                    target_chapters=3,
                    with_review=False,
                    with_polish_txt=False,
                    continue_writing=False,
                    restart=False,
                )
            )

        self.assertEqual(rc, 0)
        self.assertTrue(planner_calls)
        self.assertEqual(planner_calls[0]['max_tokens'], 65536)
        self.assertIn('command: novel plan idea', stdout.getvalue())
        self.assertIn('[pipeline] [1/', stdout.getvalue())
        self.assertEqual(executed[0], 'config_check')
        self.assertEqual(executed[-1], 'write')

        state = json.loads((paths.runtime / 'pipeline_state.json').read_text(encoding='utf-8'))
        self.assertEqual(state['status'], 'completed')
        self.assertEqual(state['last_completed_step'], 'write')
        self.assertTrue(all(step['status'] == 'completed' for step in state['steps']))

    def test_pipeline_resume_skips_completed_steps(self):
        paths = self._init_project('pipeline-resume')
        state = {
            'version': 1,
            'status': 'failed',
            'created_at': '2026-03-24T00:00:00+00:00',
            'updated_at': '2026-03-24T00:00:00+00:00',
            'inputs': {
                'idea': 'Resume test idea',
                'genre': 'xianxia',
                'tone': 'grim',
                'style': 'measured',
                'target_volumes': 2,
                'target_chapters': 3,
                'with_review': False,
                'with_polish_txt': False,
                'continue_writing': False,
            },
            'planner_summary': 'Resume remaining steps only.',
            'last_completed_step': 'validate_setting',
            'steps': [
                {'id': 'config_check', 'name': 'Config Check', 'command': 'novel config check', 'note': '', 'status': 'completed', 'error': ''},
                {'id': 'setting_build', 'name': 'Setting Build', 'command': 'novel setting build', 'note': '', 'status': 'completed', 'error': ''},
                {'id': 'validate_setting', 'name': 'Validate Setting', 'command': 'novel validate setting', 'note': '', 'status': 'completed', 'error': ''},
                {'id': 'plan_idea', 'name': 'Plan Idea', 'command': 'novel plan idea --idea "Resume test idea" --target-volumes 2 --overwrite --genre "xianxia" --tone "grim"', 'note': '', 'status': 'failed', 'error': 'network timeout'},
                {'id': 'plan_volumes', 'name': 'Plan Volumes', 'command': 'novel plan volumes 1-2 --overwrite', 'note': '', 'status': 'pending', 'error': ''},
                {'id': 'plan_stories', 'name': 'Plan Stories', 'command': 'novel plan stories 1-2 --overwrite --allow-fallback', 'note': '', 'status': 'pending', 'error': ''},
                {'id': 'plan_chapters', 'name': 'Plan Chapters', 'command': 'novel plan chapters 1-2 --overwrite', 'note': '', 'status': 'pending', 'error': ''},
                {'id': 'plan_backfill', 'name': 'Plan Backfill', 'command': 'novel plan backfill 1-2 --overwrite', 'note': '', 'status': 'pending', 'error': ''},
                {'id': 'validate_outline', 'name': 'Validate Outline', 'command': 'novel validate outline', 'note': '', 'status': 'pending', 'error': ''},
                {'id': 'setting_sync', 'name': 'Setting Sync', 'command': 'novel setting sync', 'note': '', 'status': 'pending', 'error': ''},
                {'id': 'rag_rebuild', 'name': 'RAG Rebuild', 'command': 'novel rag rebuild all', 'note': '', 'status': 'pending', 'error': ''},
                {'id': 'write', 'name': 'Write Chapters', 'command': 'novel write 1-3', 'note': '', 'status': 'pending', 'error': ''},
            ],
        }
        (paths.runtime / 'pipeline_state.json').write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')

        executed = []

        def make_handler(step_id):
            def _handler(_args):
                executed.append(step_id)
                return 0
            return _handler

        stdout = io.StringIO()
        with (
            patch.object(cli, '_handle_plan_idea', side_effect=make_handler('plan_idea')),
            patch.object(cli, '_handle_plan_volumes', side_effect=make_handler('plan_volumes')),
            patch.object(cli, '_handle_plan_stories', side_effect=make_handler('plan_stories')),
            patch.object(cli, '_handle_plan_chapters', side_effect=make_handler('plan_chapters')),
            patch.object(cli, '_handle_plan_backfill', side_effect=make_handler('plan_backfill')),
            patch.object(cli, '_handle_validate_outline', side_effect=make_handler('validate_outline')),
            patch.object(cli, '_handle_setting_sync', side_effect=make_handler('setting_sync')),
            patch.object(cli, '_handle_rag_rebuild', side_effect=make_handler('rag_rebuild')),
            patch.object(cli, '_handle_write', side_effect=make_handler('write')),
            redirect_stdout(stdout),
        ):
            rc = cli._handle_pipeline(
                argparse.Namespace(
                    idea='Resume test idea',
                    genre='xianxia',
                    tone='grim',
                    style='measured',
                    target_volumes=2,
                    target_chapters=3,
                    with_review=False,
                    with_polish_txt=False,
                    continue_writing=False,
                    restart=False,
                )
            )

        self.assertEqual(rc, 0)
        self.assertEqual(
            executed,
            ['plan_idea', 'plan_volumes', 'plan_stories', 'plan_chapters', 'plan_backfill', 'validate_outline', 'setting_sync', 'rag_rebuild', 'write'],
        )
        self.assertIn('resume from saved state', stdout.getvalue())
        self.assertNotIn('novel config check', stdout.getvalue())

        saved = json.loads((paths.runtime / 'pipeline_state.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['status'], 'completed')
        self.assertTrue(all(step['status'] == 'completed' for step in saved['steps']))

    def test_pipeline_continue_writing_builds_memory_and_starts_from_next_missing_step(self):
        paths = self._init_project('pipeline-continue')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        save_config(paths.config_file, cfg)

        (paths.setting / 'world.md').write_text('# World\n\nA disciplined frontier realm with sect politics, logistics pressure, and frontier expansion.\n', encoding='utf-8')
        (paths.setting / 'plot_blueprint.md').write_text('# Plot Blueprint\n\n## Opening\n\nBuild the first base and stabilize grain routes before the first winter crisis.\n', encoding='utf-8')
        (paths.setting / 'characters.yml').write_text('characters:\n  - id: hero\n    name: 林策\n    goal: 稳住边地粮道并建立新秩序\n    flaw: 过于克制不愿求援\n', encoding='utf-8')
        (paths.setting / 'cheats.yml').write_text('cheats:\n  - id: ledger\n    name: 天工账册\n    source: 祖传异宝\n    limit: 只能看见资源流动不能直接改写现实\n', encoding='utf-8')
        (paths.outline / 'global-outline.md').write_text('# Global Outline\n\nThe protagonist turns scattered refugees and miners into a functioning frontier city-state.\n', encoding='utf-8')
        (paths.outline / 'volume-01.md').write_text('# Volume 01\n\nThe first volume focuses on opening supply lines, recruiting allies, and surviving the first siege.\n', encoding='utf-8')
        cli._dump_yaml(paths.outline / 'volume-01-stories.yml', {'stories': [{'id': 'v01-s01', 'title': '起势', 'goal': '稳定前线秩序'}]})
        cli._dump_yaml(
            paths.outline / 'volume-01-chapters.yml',
            {
                'chapters': [
                    {
                        'chapter': 1,
                        'title': '第一章',
                        'story_unit_id': 'v01-s01',
                        'summary': 'ok',
                        'done_when': 'ok',
                        'opening_state': 'ok',
                        'ending_state': 'ok',
                        'hook': 'ok',
                        'scenes': [{'id': 's01', 'purpose': 'ok'}],
                    },
                    {
                        'chapter': 2,
                        'title': '第二章',
                        'story_unit_id': 'v01-s01',
                        'summary': 'ok',
                        'done_when': 'ok',
                        'opening_state': 'ok',
                        'ending_state': 'ok',
                        'hook': 'ok',
                        'scenes': [{'id': 's02', 'purpose': 'ok'}],
                    },
                ]
            },
        )
        (paths.chapters / '第001章.md').write_text('# 第一章\n\n已写完。\n', encoding='utf-8')
        (paths.chapters / '第002章.md').write_text('# 第二章\n\n已写完。\n', encoding='utf-8')

        summary_calls = []

        def fake_generate_text(_cfg, **kwargs):
            prompt = kwargs.get('user_prompt', '')
            if prompt.startswith('Document path:'):
                summary_calls.append(prompt)
                doc_line = prompt.splitlines()[0]
                return f'摘要: {doc_line}'
            return json.dumps(
                {
                    'summary': 'Continue from the current project state and only write the missing chapter.',
                    'volume_range': '1',
                    'write_range': '3',
                    'step_notes': {'write': 'Only chapter 3 still needs generation.'},
                },
                ensure_ascii=False,
            )

        executed = []

        def make_handler(step_id):
            def _handler(_args):
                executed.append((step_id, _args))
                return 0
            return _handler

        stdout = io.StringIO()
        with (
            patch.object(cli, 'generate_text', side_effect=fake_generate_text),
            patch.object(cli, '_handle_setting_build', side_effect=AssertionError('setting_build should be skipped in continue mode')),
            patch.object(cli, '_handle_plan_idea', side_effect=AssertionError('plan_idea should be skipped in continue mode')),
            patch.object(cli, '_handle_plan_volumes', side_effect=AssertionError('plan_volumes should be skipped in continue mode')),
            patch.object(cli, '_handle_plan_stories', side_effect=AssertionError('plan_stories should be skipped in continue mode')),
            patch.object(cli, '_handle_plan_chapters', side_effect=AssertionError('plan_chapters should be skipped in continue mode')),
            patch.object(cli, '_handle_plan_backfill', side_effect=AssertionError('plan_backfill should be skipped in continue mode')),
            patch.object(cli, '_handle_config_check', side_effect=make_handler('config_check')),
            patch.object(cli, '_handle_validate_setting', side_effect=make_handler('validate_setting')),
            patch.object(cli, '_handle_validate_outline', side_effect=make_handler('validate_outline')),
            patch.object(cli, '_handle_setting_sync', side_effect=make_handler('setting_sync')),
            patch.object(cli, '_handle_rag_rebuild', side_effect=make_handler('rag_rebuild')),
            patch.object(cli, '_handle_write', side_effect=make_handler('write')),
            redirect_stdout(stdout),
        ):
            rc = cli._handle_pipeline(
                argparse.Namespace(
                    idea='',
                    genre='',
                    tone='',
                    style='',
                    target_volumes=None,
                    target_chapters=None,
                    with_review=False,
                    with_polish_txt=False,
                    continue_writing=True,
                    restart=True,
                )
            )

        self.assertEqual(rc, 0)
        self.assertGreaterEqual(len(summary_calls), 6)
        self.assertEqual([step_id for step_id, _ in executed], ['config_check', 'validate_setting', 'validate_outline', 'setting_sync', 'rag_rebuild', 'write'])
        self.assertEqual(executed[-1][1].range, '3')
        self.assertIn('[pipeline-memory]', stdout.getvalue())

        saved = json.loads((paths.runtime / 'pipeline_state.json').read_text(encoding='utf-8'))
        self.assertIn('project_memory', saved)
        self.assertEqual(saved['project_memory']['snapshot']['existing_chapter_max'], 2)
        self.assertTrue(any(step['id'] == 'plan_idea' and step['status'] == 'completed' for step in saved['steps']))


class PipelineCommandLoopTests(CwdMixin, unittest.TestCase):
    def _init_project(self, name='pipeline-loop-book'):
        paths = init_project(self.tmp_path, name, force=True)
        os.chdir(paths.root)
        return paths

    def test_pipeline_uses_high_max_tokens_for_command_batches_and_records_completion(self):
        paths = self._init_project('pipeline-planner')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        cfg['project']['autopilot']['target_words'] = 1
        save_config(paths.config_file, cfg)

        planner_calls = []
        executed = []

        def fake_generate_text(_cfg, **kwargs):
            user_prompt = kwargs.get('user_prompt', '')
            if user_prompt.startswith('Document path:'):
                return 'memory summary'
            planner_calls.append(kwargs)
            return json.dumps(
                {
                    'summary': 'Run the next CLI commands to prepare and write the first chapter.',
                    'done': False,
                    'commands': [
                        'novel config check',
                        'novel validate setting',
                        'novel validate outline',
                        'novel setting sync',
                        'novel rag rebuild all',
                        'novel write 1',
                    ],
                },
                ensure_ascii=False,
            )

        def make_handler(step_id):
            def _handler(_args):
                executed.append(step_id)
                return 0
            return _handler

        def write_handler(_args):
            executed.append('write')
            (paths.chapters / cli._chapter_filename(1)).write_text('# Chapter 001\n\ncomplete text\n', encoding='utf-8')
            return 0

        stdout = io.StringIO()
        with (
            patch.object(cli, 'generate_text', side_effect=fake_generate_text),
            patch.object(cli, '_handle_config_check', side_effect=make_handler('config_check')),
            patch.object(cli, '_handle_validate_setting', side_effect=make_handler('validate_setting')),
            patch.object(cli, '_handle_validate_outline', side_effect=make_handler('validate_outline')),
            patch.object(cli, '_handle_setting_sync', side_effect=make_handler('setting_sync')),
            patch.object(cli, '_handle_rag_rebuild', side_effect=make_handler('rag_rebuild')),
            patch.object(cli, '_handle_write', side_effect=write_handler),
            redirect_stdout(stdout),
        ):
            rc = cli._handle_pipeline(
                argparse.Namespace(
                    idea='A builder turns a frontier outpost into a disciplined city-state.',
                    genre='xianxia',
                    tone='steady escalation',
                    style='institutional growth',
                    target_volumes=1,
                    target_chapters=1,
                    with_review=False,
                    with_polish_txt=False,
                    continue_writing=False,
                    restart=False,
                )
            )

        self.assertEqual(rc, 0)
        self.assertTrue(planner_calls)
        self.assertEqual(planner_calls[0]['max_tokens'], 65536)
        self.assertIn('command: novel write 1', stdout.getvalue())
        self.assertIn('[pipeline] [1/', stdout.getvalue())
        self.assertEqual(executed, ['config_check', 'validate_setting', 'validate_outline', 'setting_sync', 'rag_rebuild', 'write'])

        state = json.loads((paths.runtime / 'pipeline_state.json').read_text(encoding='utf-8'))
        self.assertEqual(state['status'], 'completed')
        self.assertEqual(state['agent_round'], 1)
        self.assertEqual(state['last_completed_command'], 'novel write 1')
        self.assertEqual([item['status'] for item in state['command_batches']], ['completed'])
        self.assertEqual(len(state['command_history']), 6)

    def test_pipeline_regenerates_invalid_command_batch_once(self):
        paths = self._init_project('pipeline-regenerate')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        cfg['project']['autopilot']['target_words'] = 1
        save_config(paths.config_file, cfg)

        planner_calls = []

        def fake_generate_text(_cfg, **kwargs):
            user_prompt = kwargs.get('user_prompt', '')
            if user_prompt.startswith('Document path:'):
                return 'memory summary'
            if 'CLI catalog:' not in user_prompt:
                return json.dumps(
                    {
                        'summary': 'initial planner summary',
                        'volume_range': '1',
                        'write_range': '1',
                        'step_notes': {},
                    },
                    ensure_ascii=False,
                )
            planner_calls.append(kwargs)
            if len(planner_calls) == 1:
                return json.dumps(
                    {
                        'summary': 'bad batch',
                        'done': False,
                        'commands': ['novel pipeline --continue-writing'],
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    'summary': 'good batch',
                    'done': False,
                    'commands': ['novel write 1'],
                },
                ensure_ascii=False,
            )

        def write_handler(_args):
            (paths.chapters / cli._chapter_filename(1)).write_text('# Chapter 001\n\nready\n', encoding='utf-8')
            return 0

        stdout = io.StringIO()
        with (
            patch.object(cli, 'generate_text', side_effect=fake_generate_text),
            patch.object(cli, '_handle_write', side_effect=write_handler),
            redirect_stdout(stdout),
        ):
            rc = cli._handle_pipeline(
                argparse.Namespace(
                    idea='A clerk turns tax ledgers into a path for cultivation.',
                    genre='xianxia',
                    tone='cold strategy',
                    style='resource management',
                    target_volumes=1,
                    target_chapters=1,
                    with_review=False,
                    with_polish_txt=False,
                    continue_writing=False,
                    restart=False,
                )
            )

        self.assertEqual(rc, 0)
        self.assertEqual(len(planner_calls), 2)
        self.assertIn('regenerated command batch after validation error', stdout.getvalue())

        state = json.loads((paths.runtime / 'pipeline_state.json').read_text(encoding='utf-8'))
        self.assertEqual([item['status'] for item in state['command_batches']], ['invalid', 'completed'])
        self.assertEqual(state['last_completed_command'], 'novel write 1')

    def test_pipeline_continue_writing_reads_state_builds_memory_and_only_writes_missing_chapter(self):
        paths = self._init_project('pipeline-continue')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        cfg['project']['autopilot']['target_words'] = 1
        save_config(paths.config_file, cfg)

        (paths.setting / 'world.md').write_text('# World\n\nA strict frontier state built on transport, grain, and walls.\n', encoding='utf-8')
        (paths.setting / 'plot_blueprint.md').write_text('# Plot Blueprint\n\nStabilize the frontier before the first siege.\n', encoding='utf-8')
        (paths.setting / 'characters.yml').write_text('characters:\n  - id: hero\n    name: Lin He\n', encoding='utf-8')
        (paths.setting / 'cheats.yml').write_text('cheats:\n  - id: ledger\n    name: Ledger Sight\n', encoding='utf-8')
        (paths.outline / 'global-outline.md').write_text('# Global Outline\n\nA planner forges a frontier polity.\n', encoding='utf-8')
        (paths.outline / 'volume-01.md').write_text('# Volume 01\n\nFounding the base.\n', encoding='utf-8')
        cli._dump_yaml(paths.outline / 'volume-01-stories.yml', {'stories': [{'id': 'v01-s01', 'title': 'Open the route', 'goal': 'Secure supply lines'}]})
        cli._dump_yaml(
            paths.outline / 'volume-01-chapters.yml',
            {
                'chapters': [
                    {'chapter': 1, 'title': 'Arrival', 'story_unit_id': 'v01-s01', 'summary': 'ok', 'done_when': 'ok', 'opening_state': 'ok', 'ending_state': 'ok', 'hook': 'ok', 'scenes': [{'id': 's1', 'purpose': 'ok'}, {'id': 's2', 'purpose': 'ok'}, {'id': 's3', 'purpose': 'ok'}]},
                    {'chapter': 2, 'title': 'Survey', 'story_unit_id': 'v01-s01', 'summary': 'ok', 'done_when': 'ok', 'opening_state': 'ok', 'ending_state': 'ok', 'hook': 'ok', 'scenes': [{'id': 's1', 'purpose': 'ok'}, {'id': 's2', 'purpose': 'ok'}, {'id': 's3', 'purpose': 'ok'}]},
                    {'chapter': 3, 'title': 'First Stores', 'story_unit_id': 'v01-s01', 'summary': 'ok', 'done_when': 'ok', 'opening_state': 'ok', 'ending_state': 'ok', 'hook': 'ok', 'scenes': [{'id': 's1', 'purpose': 'ok'}, {'id': 's2', 'purpose': 'ok'}, {'id': 's3', 'purpose': 'ok'}]},
                ]
            },
        )
        chapter1 = paths.chapters / cli._chapter_filename(1)
        chapter2 = paths.chapters / cli._chapter_filename(2)
        chapter1.write_text('# Chapter 001\n\nexisting one\n', encoding='utf-8')
        chapter2.write_text('# Chapter 002\n\nexisting two\n', encoding='utf-8')

        state = {
            'version': 2,
            'status': 'failed',
            'created_at': '2026-03-24T00:00:00+00:00',
            'updated_at': '2026-03-24T00:00:00+00:00',
            'inputs': {
                'idea': 'Continue from the current project state.',
                'genre': '',
                'tone': '',
                'style': '',
                'target_volumes': 1,
                'target_chapters': 3,
                'with_review': False,
                'with_polish_txt': False,
                'continue_writing': True,
            },
            'planner_summary': 'Resume after a failed write command.',
            'agent_round': 1,
            'last_completed_command': 'novel rag rebuild all',
            'last_failed_command': 'novel write 3',
            'command_batches': [{'round': 1, 'status': 'failed', 'summary': 'previous batch', 'commands': ['novel write 3'], 'error': 'network timeout'}],
            'command_history': [{'round': 1, 'index': 1, 'command': 'novel write 3', 'status': 'failed', 'error': 'network timeout', 'rc': 1}],
        }
        (paths.runtime / 'pipeline_state.json').write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')

        summary_calls = []
        executed = []

        def fake_generate_text(_cfg, **kwargs):
            prompt = kwargs.get('user_prompt', '')
            if prompt.startswith('Document path:'):
                summary_calls.append(prompt)
                return 'document memory'
            self.assertIn('novel write 3', prompt)
            return json.dumps(
                {
                    'summary': 'Resume from state and only write the missing chapter.',
                    'done': False,
                    'commands': [
                        'novel validate setting',
                        'novel validate outline',
                        'novel setting sync',
                        'novel rag rebuild all',
                        'novel write 3',
                    ],
                },
                ensure_ascii=False,
            )

        def make_handler(step_id):
            def _handler(_args):
                executed.append((step_id, _args))
                return 0
            return _handler

        def write_handler(_args):
            executed.append(('write', _args))
            self.assertTrue(_args.skip_existing)
            self.assertEqual(_args.range, '3')
            (paths.chapters / cli._chapter_filename(3)).write_text('# Chapter 003\n\nfresh text\n', encoding='utf-8')
            return 0

        stdout = io.StringIO()
        with (
            patch.object(cli, 'generate_text', side_effect=fake_generate_text),
            patch.object(cli, '_handle_validate_setting', side_effect=make_handler('validate_setting')),
            patch.object(cli, '_handle_validate_outline', side_effect=make_handler('validate_outline')),
            patch.object(cli, '_handle_setting_sync', side_effect=make_handler('setting_sync')),
            patch.object(cli, '_handle_rag_rebuild', side_effect=make_handler('rag_rebuild')),
            patch.object(cli, '_handle_write', side_effect=write_handler),
            redirect_stdout(stdout),
        ):
            rc = cli._handle_pipeline(
                argparse.Namespace(
                    idea='',
                    genre='',
                    tone='',
                    style='',
                    target_volumes=None,
                    target_chapters=None,
                    with_review=False,
                    with_polish_txt=False,
                    continue_writing=True,
                    restart=False,
                )
            )

        self.assertEqual(rc, 0)
        self.assertGreaterEqual(len(summary_calls), 6)
        self.assertEqual([step_id for step_id, _ in executed], ['validate_setting', 'validate_outline', 'setting_sync', 'rag_rebuild', 'write'])
        self.assertIn('[pipeline-memory]', stdout.getvalue())
        self.assertTrue('[pipeline] new run initialized' in stdout.getvalue() or 'resume from saved state' in stdout.getvalue())
        self.assertEqual(chapter1.read_text(encoding='utf-8'), '# Chapter 001\n\nexisting one\n')
        self.assertEqual(chapter2.read_text(encoding='utf-8'), '# Chapter 002\n\nexisting two\n')

        saved = json.loads((paths.runtime / 'pipeline_state.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['status'], 'completed')
        self.assertIn('project_memory', saved)
        self.assertEqual(saved['project_memory']['snapshot']['existing_chapter_max'], 3)
        self.assertEqual(saved['last_completed_command'], 'novel write 3')


class CompletionValidationTests(unittest.TestCase):
    def test_contains_enough_terms_accepts_fuzzy_overlap_for_long_chinese_requirement(self):
        ok, hits = cli._contains_enough_terms(
            '他终于稳住营地局势，拿下落脚地，还看见了后面更大的麻烦。',
            '主角最终拿下第一块落脚地，并意识到后续还有更大麻烦',
            min_hits=1,
        )
        self.assertTrue(ok)
        self.assertTrue(hits)

    def test_validate_chapter_completion_allows_scene_purpose_and_end_state_fallback(self):
        report = cli._validate_chapter_completion(
            '# 第001章\n\n他稳住了局面，拿下落脚地，最后发现后续还有更大的麻烦。',
            {
                'done_when': '拿下第一块落脚地',
                'hook': '后续还有更大麻烦',
                'scenes': [
                    {'id': 'c001-s1', 'purpose': '稳住局面', 'must_happen': ['抽象计划节点甲'], 'end_state': '拿下落脚地'},
                    {'id': 'c001-s2', 'purpose': '发现新危机', 'must_happen': ['抽象计划节点乙'], 'end_state': '后续还有更大麻烦'},
                ],
            },
            target_words=800,
        )
        self.assertTrue(report['done_when']['ok'])
        self.assertTrue(report['hook']['ok'])
        self.assertEqual(report['scene_coverage']['covered'], 2)

    def test_validate_chapter_completion_accepts_hook_from_larger_tail_window(self):
        body = '# 第006章\n\n' + ('铺垫' * 500) + '最后他意识到后面还有更大的麻烦，真正的敌人还没出手。' + ('收束' * 120)
        report = cli._validate_chapter_completion(
            body,
            {
                'done_when': '真正站稳脚跟',
                'ending_state': '真正站稳脚跟',
                'hook': '后面还有更大的麻烦',
                'scenes': [
                    {'id': 'c006-s1', 'purpose': '站稳脚跟', 'must_happen': [], 'end_state': '真正站稳脚跟'},
                    {'id': 'c006-s2', 'purpose': '抛出更大威胁', 'must_happen': [], 'end_state': '后面还有更大的麻烦'},
                ],
            },
            target_words=1600,
        )
        self.assertTrue(report['hook']['ok'])

    def test_validate_chapter_completion_accepts_small_length_overflow_within_tolerance(self):
        body = '# 第006章\n\n' + ('正文' * 1720)
        report = cli._validate_chapter_completion(
            body,
            {
                'done_when': '正文',
                'hook': '',
                'scenes': [{'id': 'c006-s1', 'purpose': '正文', 'must_happen': [], 'end_state': '正文'}],
            },
            target_words=2500,
        )
        self.assertTrue(report['length_ok'])

    def test_validate_chapter_completion_does_not_fail_only_for_length(self):
        body = '# Chapter 006\n\n' + ('Progress moved forward. ' * 220) + 'The chapter closed cleanly.'
        report = cli._validate_chapter_completion(
            body,
            {
                'done_when': 'Progress moved forward',
                'hook': '',
                'scenes': [
                    {'id': 'c006-s1', 'purpose': 'Progress moved forward', 'must_happen': [], 'end_state': 'Progress moved forward'},
                    {'id': 'c006-s2', 'purpose': 'chapter closed cleanly', 'must_happen': [], 'end_state': 'chapter closed cleanly'},
                ],
            },
            target_words=1200,
        )
        self.assertFalse(report['length_ok'])
        self.assertTrue(report['passed'])


class PipelinePlanningGuardTests(CwdMixin, unittest.TestCase):
    def _init_project(self, name='pipeline-guard-book'):
        paths = init_project(self.tmp_path, name, force=True)
        os.chdir(paths.root)
        return paths

    def test_pipeline_fallback_commands_do_not_emit_polish_txt_and_do_not_write_past_plans(self):
        paths = self._init_project('pipeline-guard')
        snapshot = {
            'setting_ready': True,
            'global_outline_ready': True,
            'volume_md_ready': True,
            'story_ready': False,
            'chapter_ready': False,
            'backfill_ready': False,
            'existing_chapter_max': 18,
            'planned_chapter_max': 18,
        }
        commands = cli._pipeline_fallback_commands(
            paths,
            {
                'idea': 'continue',
                'genre': '',
                'tone': '',
                'style': '',
                'target_volumes': 3,
                'target_chapters': 19,
                'with_review': False,
                'with_polish_txt': True,
                'continue_writing': True,
            },
            snapshot,
            default_config(),
        )
        self.assertFalse(any('polish-txt' in item for item in commands))
        self.assertFalse(any(item.startswith('novel write 19') for item in commands))
        self.assertTrue(any(item.startswith('novel plan stories') for item in commands))
        self.assertTrue(any(item.startswith('novel plan chapters') for item in commands))

    def test_validate_pipeline_command_against_state_rejects_write_beyond_planned_chapters(self):
        args = cli._validated_pipeline_cli_args('novel write 19 --skip-existing', continue_writing=True)
        error = cli._validate_pipeline_command_against_state(args, {'planned_chapter_max': 18})
        self.assertIn('exceeds planned chapters', error)

    def test_resolve_pipeline_inputs_prefers_config_targets_over_saved_state_in_continue_mode(self):
        paths = self._init_project('pipeline-config-targets')
        cfg = default_config()
        cfg['project']['autopilot']['target_chapters'] = 800
        cfg['project']['autopilot']['target_volumes'] = 6
        saved_state = {
            'inputs': {
                'idea': 'old',
                'genre': '',
                'tone': '',
                'style': '',
                'target_volumes': 2,
                'target_chapters': 6,
                'with_review': False,
                'with_polish_txt': False,
                'continue_writing': True,
            }
        }
        inputs = cli._resolve_pipeline_inputs(
            paths,
            cfg,
            {
                'project': {
                    'autopilot': {
                        'target_chapters': 800,
                        'target_volumes': 6,
                    }
                }
            },
            {
                'idea': '',
                'genre': '',
                'tone': '',
                'style': '',
                'target_volumes': 0,
                'target_chapters': 0,
                'with_review': False,
                'with_polish_txt': False,
                'continue_writing': True,
            },
            saved_state,
        )
        self.assertEqual(inputs['target_volumes'], 6)
        self.assertEqual(inputs['target_chapters'], 800)

    def test_pipeline_falls_back_to_deterministic_commands_after_repeated_invalid_write_batches(self):
        paths = self._init_project('pipeline-fallback-after-invalid')
        cfg = default_config()
        cfg['llm']['base_url'] = 'https://example.com/v1'
        cfg['llm']['model'] = 'demo-model'
        cfg['project']['autopilot']['target_words'] = 1
        save_config(paths.config_file, cfg)

        (paths.setting / 'world.md').write_text('# World\n\nready\n', encoding='utf-8')
        (paths.setting / 'plot_blueprint.md').write_text('# Plot\n\nready\n', encoding='utf-8')
        (paths.setting / 'characters.yml').write_text('characters:\n  - id: hero\n    name: Lin He\n', encoding='utf-8')
        (paths.setting / 'cheats.yml').write_text('cheats:\n  - id: ledger\n    name: Ledger Sight\n', encoding='utf-8')
        (paths.outline / 'global-outline.md').write_text('# Global Outline\n\nready\n', encoding='utf-8')
        (paths.outline / 'volume-01.md').write_text('# Volume 01\n\nready\n', encoding='utf-8')
        (paths.outline / 'volume-02.md').write_text('# Volume 02\n\nready\n', encoding='utf-8')
        cli._dump_yaml(paths.outline / 'volume-01-stories.yml', {'stories': [{'id': 'v01-s01', 'title': 'S1', 'goal': 'G1'}]})
        cli._dump_yaml(paths.outline / 'volume-02-stories.yml', {'stories': [{'id': 'v02-s01', 'title': 'S2', 'goal': 'G2'}]})
        cli._dump_yaml(paths.outline / 'volume-01-chapters.yml', {'chapters': [{'chapter': i, 'title': f'C{i}', 'story_unit_id': 'v01-s01', 'summary': 'ok', 'done_when': 'ok', 'opening_state': 'ok', 'ending_state': 'ok', 'hook': 'ok', 'scenes': [{'id': 's1', 'purpose': 'ok'}, {'id': 's2', 'purpose': 'ok'}, {'id': 's3', 'purpose': 'ok'}]} for i in range(1, 11)]})
        cli._dump_yaml(paths.outline / 'volume-02-chapters.yml', {'chapters': [{'chapter': i, 'title': f'C{i}', 'story_unit_id': 'v02-s01', 'summary': 'ok', 'done_when': 'ok', 'opening_state': 'ok', 'ending_state': 'ok', 'hook': 'ok', 'scenes': [{'id': 's1', 'purpose': 'ok'}, {'id': 's2', 'purpose': 'ok'}, {'id': 's3', 'purpose': 'ok'}]} for i in range(11, 19)]})
        for i in range(1, 19):
            (paths.chapters / cli._chapter_filename(i)).write_text(f'# Chapter {i:03d}\n\nready\n', encoding='utf-8')

        planner_calls = []
        executed = []

        def fake_generate_text(_cfg, **kwargs):
            user_prompt = kwargs.get('user_prompt', '')
            if user_prompt.startswith('Document path:'):
                return 'memory summary'
            if 'CLI catalog:' not in user_prompt:
                return json.dumps({'summary': 'initial', 'volume_range': '1-6', 'write_range': '19-24', 'step_notes': {}}, ensure_ascii=False)
            planner_calls.append(user_prompt)
            return json.dumps({'summary': 'bad write batch', 'done': False, 'commands': ['novel write 19-24 --skip-existing']}, ensure_ascii=False)

        def make_handler(step_id):
            def _handler(_args):
                executed.append(step_id)
                return 0
            return _handler

        stdout = io.StringIO()
        with (
            patch.object(cli, 'generate_text', side_effect=fake_generate_text),
            patch.object(cli, '_handle_config_check', side_effect=make_handler('config_check')),
            patch.object(cli, '_handle_validate_setting', side_effect=make_handler('validate_setting')),
            patch.object(cli, '_handle_plan_idea', side_effect=make_handler('plan_idea')),
            patch.object(cli, '_handle_plan_volumes', side_effect=make_handler('plan_volumes')),
            patch.object(cli, '_handle_plan_stories', side_effect=make_handler('plan_stories')),
            patch.object(cli, '_handle_plan_chapters', side_effect=make_handler('plan_chapters')),
            patch.object(cli, '_handle_plan_backfill', side_effect=make_handler('plan_backfill')),
            patch.object(cli, '_handle_validate_outline', side_effect=make_handler('validate_outline')),
            patch.object(cli, '_handle_setting_sync', side_effect=make_handler('setting_sync')),
            patch.object(cli, '_handle_rag_rebuild', side_effect=make_handler('rag_rebuild')),
            redirect_stdout(stdout),
        ):
            rc = cli._handle_pipeline(
                argparse.Namespace(
                    idea='',
                    genre='',
                    tone='',
                    style='',
                    target_volumes=None,
                    target_chapters=None,
                    with_review=False,
                    with_polish_txt=False,
                    continue_writing=True,
                    restart=True,
                )
            )

        self.assertEqual(rc, 1)
        self.assertIn('fallback to deterministic command batch after validation error', stdout.getvalue())
        self.assertNotIn('failed before execution', stdout.getvalue())
        self.assertIn('plan_idea', executed)
        self.assertIn('plan_chapters', executed)
        self.assertIn('plan_backfill', executed)


if __name__ == '__main__':
    unittest.main()
