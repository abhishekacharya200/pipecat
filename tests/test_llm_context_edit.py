#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Unit tests for LLMContextEdit."""

import copy
import unittest

from pipecat.processors.aggregators.llm_context import LLMContext, LLMSpecificMessage
from pipecat.processors.aggregators.llm_context_edit import LLMContextEdit, LLMContextInsertion


def _user(text):
    return {"role": "user", "content": text}


def _assistant(text):
    return {"role": "assistant", "content": text}


def _same_objects(messages, expected):
    return len(messages) == len(expected) and all(
        message is other for message, other in zip(messages, expected)
    )


class TestLLMContextEdit(unittest.TestCase):
    """Tests for resolving a new message list into an LLMContextEdit and applying it."""

    def setUp(self):
        self.system = {"role": "system", "content": "You are helpful."}
        self.question = _user("What's the weather?")
        self.answer = _assistant("It's sunny.")
        self.messages = [self.system, self.question, self.answer]

    # -- Resolving -----------------------------------------------------------

    def test_an_unchanged_list_resolves_to_an_empty_edit(self):
        edit = LLMContextEdit.resolve(self.messages, list(self.messages))

        self.assertEqual(edit, LLMContextEdit(removals=[], insertions=[]))

    def test_resolving_leaves_the_messages_unchanged(self):
        LLMContextEdit.resolve(self.messages, [_user("Something else.")])

        self.assertTrue(_same_objects(self.messages, [self.system, self.question, self.answer]))

    def test_a_dropped_message_is_removed(self):
        edit = LLMContextEdit.resolve(self.messages, [self.system, self.question])

        self.assertTrue(_same_objects(edit.removals, [self.answer]))
        self.assertEqual(edit.insertions, [])

    def test_a_new_message_is_inserted_after_the_kept_message_before_it(self):
        note = {"role": "developer", "content": "The user is a pilot."}

        edit = LLMContextEdit.resolve(
            self.messages, [self.system, note, self.question, self.answer]
        )

        self.assertEqual(edit.removals, [])
        self.assertEqual(len(edit.insertions), 1)
        self.assertIs(edit.insertions[0].after, self.system)
        self.assertTrue(_same_objects(edit.insertions[0].messages, [note]))

    def test_a_new_message_at_the_front_is_inserted_at_the_start(self):
        note = {"role": "developer", "content": "The user is a pilot."}

        edit = LLMContextEdit.resolve(self.messages, [note, *self.messages])

        self.assertEqual(edit.insertions, [LLMContextInsertion(after=None, messages=[note])])

    def test_a_whole_new_list_removes_every_message_and_inserts_at_the_start(self):
        fresh = [_user("Start over.")]

        edit = LLMContextEdit.resolve(self.messages, fresh)

        self.assertTrue(_same_objects(edit.removals, self.messages))
        self.assertEqual(edit.insertions, [LLMContextInsertion(after=None, messages=fresh)])

    def test_an_empty_new_list_removes_every_message(self):
        edit = LLMContextEdit.resolve(self.messages, [])

        self.assertTrue(_same_objects(edit.removals, self.messages))
        self.assertEqual(edit.insertions, [])

    def test_new_messages_in_separate_places_are_inserted_as_separate_groups(self):
        first = {"role": "developer", "content": "First note."}
        second = {"role": "developer", "content": "Second note."}

        edit = LLMContextEdit.resolve(
            self.messages, [self.system, first, self.question, self.answer, second]
        )

        self.assertEqual(len(edit.insertions), 2)
        self.assertIs(edit.insertions[0].after, self.system)
        self.assertTrue(_same_objects(edit.insertions[0].messages, [first]))
        self.assertIs(edit.insertions[1].after, self.answer)
        self.assertTrue(_same_objects(edit.insertions[1].messages, [second]))

    def test_an_equal_copy_of_a_message_keeps_the_message(self):
        copies = copy.deepcopy(self.messages)

        edit = LLMContextEdit.resolve(self.messages, copies)

        self.assertEqual(edit, LLMContextEdit(removals=[], insertions=[]))

    def test_a_copy_changed_in_place_replaces_its_original(self):
        copies = copy.deepcopy(self.messages)
        copies[2]["content"] = "[removed]"

        edit = LLMContextEdit.resolve(self.messages, copies)

        self.assertTrue(_same_objects(edit.removals, [self.answer]))
        self.assertEqual(len(edit.insertions), 1)
        self.assertIs(edit.insertions[0].after, self.question)
        self.assertTrue(_same_objects(edit.insertions[0].messages, [copies[2]]))

    def test_dropping_the_first_of_two_equal_messages_removes_only_that_one(self):
        first_yes = _user("Yes.")
        reply = _assistant("Great.")
        second_yes = _user("Yes.")
        messages = [first_yes, reply, second_yes]

        edit = LLMContextEdit.resolve(messages, copy.deepcopy([reply, second_yes]))

        self.assertTrue(_same_objects(edit.removals, [first_yes]))
        self.assertEqual(edit.insertions, [])

    def test_a_message_object_in_both_lists_stands_only_for_itself(self):
        first_yes = _user("Yes.")
        reply = _assistant("Great.")
        messages = [first_yes, reply]
        another_yes = _user("Yes.")
        new_messages = [another_yes, reply, first_yes]

        edit = LLMContextEdit.resolve(messages, new_messages)
        edit.apply(messages)

        self.assertTrue(_same_objects(messages, new_messages))

    def test_a_moved_message_is_removed_and_inserted_at_its_new_place(self):
        edit = LLMContextEdit.resolve(self.messages, [self.system, self.answer, self.question])

        self.assertEqual(len(edit.removals), 1)
        self.assertEqual(len(edit.insertions), 1)
        self.assertEqual(len(edit.insertions[0].messages), 1)
        self.assertIs(edit.removals[0], edit.insertions[0].messages[0])

    def test_a_service_specific_message_is_compared_like_any_other(self):
        specific = LLMSpecificMessage(llm="google", message={"parts": [{"text": "hi"}]})
        messages = [self.system, specific, self.question]

        kept = LLMContextEdit.resolve(messages, copy.deepcopy(messages))
        dropped = LLMContextEdit.resolve(messages, [self.system, self.question])

        self.assertEqual(kept, LLMContextEdit(removals=[], insertions=[]))
        self.assertTrue(_same_objects(dropped.removals, [specific]))

    # -- Applying ------------------------------------------------------------

    def test_applying_a_resolved_edit_gives_the_new_list(self):
        note = {"role": "developer", "content": "A note."}
        new_lists = [
            [],
            list(self.messages),
            [self.system],
            [self.answer],
            [self.system, self.answer],
            [note, *self.messages],
            [*self.messages, note],
            [self.system, note, self.answer],
            [self.answer, self.question, self.system],
            [_user("Start over.")],
            copy.deepcopy(self.messages),
        ]
        for new_messages in new_lists:
            with self.subTest(new_messages=new_messages):
                messages = list(self.messages)

                LLMContextEdit.resolve(messages, new_messages).apply(messages)

                self.assertEqual(messages, new_messages)

    def test_applying_keeps_the_kept_message_objects(self):
        messages = list(self.messages)
        copies = copy.deepcopy(self.messages)
        copies[2]["content"] = "[removed]"

        LLMContextEdit.resolve(messages, copies).apply(messages)

        self.assertTrue(_same_objects(messages, [self.system, self.question, copies[2]]))

    def test_a_message_added_after_resolving_stays_when_every_message_is_replaced(self):
        messages = list(self.messages)
        fresh = _user("Start over.")
        edit = LLMContextEdit.resolve(messages, [fresh])
        late = _assistant("Have a nice day!")
        messages.append(late)

        edit.apply(messages)

        self.assertTrue(_same_objects(messages, [fresh, late]))

    def test_a_message_added_after_resolving_follows_an_insertion_at_the_end(self):
        messages = list(self.messages)
        note = {"role": "developer", "content": "A note."}
        edit = LLMContextEdit.resolve(messages, [*messages, note])
        late = _user("Thanks.")
        messages.append(late)

        edit.apply(messages)

        self.assertTrue(
            _same_objects(messages, [self.system, self.question, self.answer, note, late])
        )

    def test_a_message_object_the_new_list_holds_twice_ends_up_in_both_places(self):
        messages = [self.question, self.answer]
        note = {"role": "developer", "content": "A note."}
        new_messages = [self.answer, self.question, self.answer, note]

        LLMContextEdit.resolve(messages, new_messages).apply(messages)

        self.assertTrue(_same_objects(messages, new_messages))

    def test_a_removal_of_a_message_the_list_lost_is_skipped(self):
        messages = list(self.messages)
        edit = LLMContextEdit.resolve(messages, [self.system, self.question])
        messages.remove(self.answer)

        edit.apply(messages)

        self.assertTrue(_same_objects(messages, [self.system, self.question]))

    def test_an_insertion_after_a_message_the_list_lost_goes_at_the_end(self):
        messages = list(self.messages)
        note = {"role": "developer", "content": "A note."}
        edit = LLMContextEdit.resolve(messages, [self.system, note, self.question, self.answer])
        messages.remove(self.system)

        edit.apply(messages)

        self.assertTrue(_same_objects(messages, [self.question, self.answer, note]))

    def test_an_equal_message_that_is_another_object_is_not_removed(self):
        messages = [_user("Yes."), _assistant("Great.")]
        edit = LLMContextEdit(removals=[_user("Yes.")], insertions=[])

        edit.apply(messages)

        self.assertEqual(messages, [_user("Yes."), _assistant("Great.")])

    def test_context_apply_edit_edits_the_contexts_messages(self):
        context = LLMContext(messages=list(self.messages))
        fresh = _user("Start over.")
        edit = LLMContextEdit.resolve(context.get_messages(), [self.system, fresh])

        context.apply_edit(edit)

        self.assertTrue(_same_objects(context.get_messages(), [self.system, fresh]))
