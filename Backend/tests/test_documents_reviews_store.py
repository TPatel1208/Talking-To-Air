"""The review storage's behaviour, written once and run against each store."""
import asyncio
import unittest

from tta_backend.documents.model import (
    DocumentNotFound,
    ReviewBusy,
    ReviewClosed,
    ReviewConflict,
    ReviewNotFound,
)
from tta_backend.documents.store import InMemoryDocumentStore


def conflict(n: int = 1, **kwargs) -> ReviewConflict:
    values = dict(
        section_id=f"sec_{n}", quote=f"Ozone was high {n}.", other_section_id=f"sec_o{n}",
        other_quote=f"Ozone was low {n}.", reason="They disagree.", fingerprint=f"f{n}",
    )
    values.update(kwargs)
    return ReviewConflict(**values)


class ReviewStoreContract:
    """Mixed into a test case that sets ``self.store``."""

    async def make_document(self, user: str = "user-a"):
        return await self.store.create_document(user, "Report")

    async def test_a_review_starts_reviewing_and_reads_back(self):
        document = await self.make_document()
        job = await self.store.start_review("user-a", document.id)
        self.assertEqual((job.status, job.document_id, job.user_id), ("reviewing", document.id, "user-a"))
        self.assertEqual((job.run_id, job.versions, job.conflicts, job.reason), (None, {}, (), None))
        self.assertEqual(await self.store.get_review("user-a", job.id), job)
        self.assertEqual(await self.store.reviews("user-a", document.id), [job])

    async def test_a_document_has_one_review_under_way_at_a_time(self):
        document = await self.make_document()
        job = await self.store.start_review("user-a", document.id)
        with self.assertRaises(ReviewBusy):
            await self.store.start_review("user-a", document.id)
        other = await self.make_document()
        await self.store.start_review("user-a", other.id)
        await self.store.update_review("user-a", job.id, "done")
        self.assertEqual((await self.store.start_review("user-a", document.id)).status, "reviewing")

    async def test_starts_at_once_leave_one_review(self):
        document = await self.make_document()
        results = await asyncio.gather(
            *(self.store.start_review("user-a", document.id) for _ in range(5)), return_exceptions=True,
        )
        self.assertEqual(sum(not isinstance(r, Exception) for r in results), 1)
        self.assertTrue(all(isinstance(r, ReviewBusy) for r in results if isinstance(r, Exception)))

    async def test_another_users_document_and_review_are_missing(self):
        document = await self.make_document()
        with self.assertRaises(DocumentNotFound):
            await self.store.start_review("user-b", document.id)
        with self.assertRaises(DocumentNotFound):
            await self.store.reviews("user-b", document.id)
        job = await self.store.start_review("user-a", document.id)
        for call in (
            self.store.get_review("user-b", job.id),
            self.store.update_review("user-b", job.id, "cancelled"),
            self.store.touch_review("user-b", job.id),
        ):
            with self.assertRaises(ReviewNotFound):
                await call
        with self.assertRaises(ReviewNotFound):
            await self.store.get_review("user-a", "rev_missing")
        self.assertEqual((await self.store.get_review("user-a", job.id)).status, "reviewing")

    async def test_an_update_keeps_what_it_is_not_given(self):
        document = await self.make_document()
        job = await self.store.start_review("user-a", document.id)
        first = await self.store.update_review(
            "user-a", job.id, "reviewing", run_id="run_1", versions={"sec_1": 3, "sec_2": 0},
            conflicts=[conflict(1, comment_id="com_1", rewrite_id="rw_1", note="n")],
        )
        self.assertEqual((first.run_id, first.versions), ("run_1", {"sec_1": 3, "sec_2": 0}))
        second = await self.store.update_review("user-a", job.id, "reviewing", reason="Left one out.")
        self.assertEqual((second.run_id, second.versions, second.conflicts), (first.run_id, first.versions, first.conflicts))
        done = await self.store.update_review("user-a", job.id, "done", conflicts=[conflict(2)])
        self.assertEqual((done.run_id, done.versions, done.reason), ("run_1", first.versions, None))
        self.assertEqual(done.conflicts, (conflict(2),))
        self.assertEqual(await self.store.get_review("user-a", job.id), done)

    async def test_conflicts_round_trip_with_every_field(self):
        document = await self.make_document()
        job = await self.store.start_review("user-a", document.id)
        mine = [conflict(1), conflict(2, comment_id="com_2", rewrite_id="rw_2", note="No fix.")]
        await self.store.update_review("user-a", job.id, "done", conflicts=mine)
        got = (await self.store.get_review("user-a", job.id)).conflicts
        self.assertEqual(got, tuple(mine))
        self.assertEqual((got[0].comment_id, got[0].rewrite_id, got[0].note), (None, None, None))

    async def test_reads_are_copies(self):
        document = await self.make_document()
        job = await self.store.start_review("user-a", document.id)
        versions = {"sec_1": 1}
        got = await self.store.update_review("user-a", job.id, "reviewing", versions=versions)
        versions["sec_1"] = 9
        got.versions["sec_1"] = 8
        self.assertEqual((await self.store.get_review("user-a", job.id)).versions, {"sec_1": 1})

    async def test_an_ended_review_is_closed_and_expect_is_checked(self):
        document = await self.make_document()
        job = await self.store.start_review("user-a", document.id)
        with self.assertRaises(ReviewClosed):
            await self.store.update_review("user-a", job.id, "done", expect="done")  # type: ignore[arg-type]
        ended = await self.store.update_review("user-a", job.id, "cancelled", expect="reviewing")
        with self.assertRaises(ReviewClosed):
            await self.store.update_review("user-a", job.id, "done")
        self.assertEqual((await self.store.get_review("user-a", job.id)).status, "cancelled")
        self.assertEqual((await self.store.get_review("user-a", job.id)).updated_at, ended.updated_at)

    async def test_a_review_that_does_not_fit_is_refused(self):
        document = await self.make_document()
        job = await self.store.start_review("user-a", document.id)
        for kwargs in (
            {"status": "nonsense"}, {"status": "done", "reason": "x" * 4001},
            {"status": "done", "versions": {"a": "1"}}, {"status": "done", "versions": {"a": True}},
            {"status": "done", "conflicts": [{"section_id": "a"}]}, {"status": "done", "reason": "a\x00b"},
            {"status": "done", "conflicts": [conflict(1, quote="a\x00b")]},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                await self.store.update_review("user-a", job.id, **kwargs)
        self.assertEqual((await self.store.get_review("user-a", job.id)).status, "reviewing")

    async def test_reviews_come_oldest_first(self):
        document = await self.make_document()
        ids = []
        for _ in range(3):
            job = await self.store.start_review("user-a", document.id)
            await self.store.update_review("user-a", job.id, "done")
            ids.append(job.id)
        self.assertEqual([j.id for j in await self.store.reviews("user-a", document.id)], ids)

    async def test_a_touched_review_is_not_stale_and_an_ended_one_is_left_alone(self):
        document = await self.make_document()
        job = await self.store.start_review("user-a", document.id)
        moment = (await self.store.get_review("user-a", job.id)).updated_at
        await self.store.touch_review("user-a", job.id)
        touched = await self.store.get_review("user-a", job.id)
        self.assertGreater(touched.updated_at, moment)
        self.assertEqual(await self.store.stop_stale_reviews("gone", before=moment), 0)
        ended = await self.store.update_review("user-a", job.id, "done")
        await self.store.touch_review("user-a", job.id)
        self.assertEqual((await self.store.get_review("user-a", job.id)).updated_at, ended.updated_at)

    async def test_only_reviews_under_way_and_gone_quiet_are_stopped(self):
        quiet = await self.make_document()
        ended = await self.make_document()
        recent = await self.make_document()
        old = await self.store.start_review("user-a", quiet.id)
        finished = await self.store.start_review("user-a", ended.id)
        finished = await self.store.update_review("user-a", finished.id, "done")
        moment = (await self.store.get_review("user-a", finished.id)).updated_at
        newer = await self.store.start_review("user-a", recent.id)
        self.assertEqual(await self.store.stop_stale_reviews("The app restarted.", before=moment), 1)
        stopped = await self.store.get_review("user-a", old.id)
        self.assertEqual((stopped.status, stopped.reason), ("failed", "The app restarted."))
        self.assertEqual((await self.store.get_review("user-a", finished.id)).status, "done")
        self.assertEqual((await self.store.get_review("user-a", newer.id)).status, "reviewing")
        self.assertEqual((await self.store.start_review("user-a", quiet.id)).status, "reviewing")

    async def test_a_reviewer_comment_may_be_inconsistent(self):
        document = await self.make_document()
        section = await self.store.add_section("user-a", document.id, key="intro", title="Intro")
        comment = await self.store.add_comment(
            "user-a", section.id, body="Disagrees with Methods.", quote="Ozone was high.",
            category="inconsistent", author_kind="reviewer",
        )
        got = await self.store.get_comment("user-a", comment.id)
        self.assertEqual((got.category, got.author_kind), ("inconsistent", "reviewer"))
        with self.assertRaises(ValueError):
            await self.store.add_comment("user-a", section.id, body="x", category="nonsense")  # type: ignore[arg-type]


class InMemoryReviewStoreTests(ReviewStoreContract, unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.store = InMemoryDocumentStore()


if __name__ == "__main__":
    unittest.main()
