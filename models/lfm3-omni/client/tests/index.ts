// The test suite of LFM3-Omni, for its developer page.

import type { TestSuite } from '@infer/browser/test-suite';
import { answerTest } from './answer.ts';
import { profileTest } from './profile.ts';
import { speechTest } from './speech.ts';
import { randomSpeechTest } from './random-speech.ts';
import { spokenAnswerTest } from './spoken-answer.ts';
import { streamedSpeechTest } from './streamed-speech.ts';
import { typedSpeechTest } from './typed-speech.ts';

export const suite: TestSuite = {
    model: 'lfm3-omni',
    title: 'LFM3-Omni',
    tests: [answerTest, profileTest, speechTest, spokenAnswerTest, randomSpeechTest, typedSpeechTest, streamedSpeechTest],
};
