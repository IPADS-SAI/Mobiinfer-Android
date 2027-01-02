package com.mobiinfer.demo;

import android.content.Context;
import android.content.res.Configuration;
import android.graphics.Color;
import android.graphics.Typeface;
import android.text.style.RelativeSizeSpan;
import android.util.DisplayMetrics;
import android.util.TypedValue;

import androidx.annotation.NonNull;
import androidx.core.content.ContextCompat;

import com.mobiinfer.demo.math.MarkdownMathPlugin;

import org.commonmark.node.Node;

import java.util.List;

import io.noties.markwon.AbstractMarkwonPlugin;
import io.noties.markwon.Markwon;
import io.noties.markwon.MarkwonPlugin;
import io.noties.markwon.MarkwonVisitor;
import io.noties.markwon.SpannableBuilder;
import io.noties.markwon.core.MarkwonTheme;
import io.noties.markwon.ext.tables.TablePlugin;
import io.noties.markwon.ext.tables.TableRowSpan;
import io.noties.markwon.ext.tables.TableTheme;
import io.noties.markwon.syntax.Prism4jTheme;
import io.noties.markwon.syntax.Prism4jThemeDarkula;
import io.noties.markwon.syntax.Prism4jThemeDefault;
import io.noties.markwon.syntax.SyntaxHighlightPlugin;
import io.noties.prism4j.annotations.PrismBundle;

// Bundle only Python; other code blocks retain ordinary Markdown formatting.
@PrismBundle(include = {"python"}, grammarLocatorClassName = ".PythonGrammarLocator")
public final class MarkdownRenderer {
    private MarkdownRenderer() {}

    /** Heading scale tuned for 15.5sp chat body text (Markwon defaults start at 2x). */
    private static final float[] HEADING_SIZES = {1.42f, 1.25f, 1.12f, 1.0f, 0.92f, 0.86f};
    /** Scale Markdown table cells down (~13sp) so 3-4 column tables wrap cleanly on phones. */
    private static final float TABLE_TEXT_SCALE = 0.84f;

    private static int spToPx(DisplayMetrics metrics, float sp) {
        return Math.round(TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, sp, metrics));
    }

    private static SyntaxHighlightPlugin syntaxPlugin(Context context) {
        boolean dark = (context.getResources().getConfiguration().uiMode
                & Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES;
        Prism4jTheme theme = dark ? Prism4jThemeDarkula.create() : Prism4jThemeDefault.create();
        return SyntaxHighlightPlugin.create(new CachingPrism4j(new PythonGrammarLocator()), theme);
    }

    /**
     * Chat-scoped Markdown styling. Registered after {@link #syntaxPlugin} so its code colors
     * win over the Prism theme defaults while Prism keeps token highlighting.
     */
    private static MarkwonPlugin chatThemePlugin(Context context, boolean scaleTables) {
        DisplayMetrics metrics = context.getResources().getDisplayMetrics();
        float density = metrics.density;
        int codeBackground = ContextCompat.getColor(context, R.color.chat_code_bg);
        int codeText = ContextCompat.getColor(context, R.color.chat_code_text);
        int inlineCodeSize = spToPx(metrics, 13.5f);
        int codeBlockSize = spToPx(metrics, 13f);
        int hairline = ContextCompat.getColor(context, R.color.chat_composer_stroke);
        int secondary = ContextCompat.getColor(context, R.color.chat_text_tertiary);
        int link = ContextCompat.getColor(context, R.color.chat_link);
        return new AbstractMarkwonPlugin() {
            @Override
            public void configureTheme(@NonNull MarkwonTheme.Builder builder) {
                builder
                        .codeBackgroundColor(codeBackground)
                        .codeBlockBackgroundColor(codeBackground)
                        .codeTextColor(codeText)
                        .codeBlockTextColor(codeText)
                        .codeTextSize(inlineCodeSize)
                        .codeBlockTextSize(codeBlockSize)
                        .codeTypeface(Typeface.MONOSPACE)
                        .codeBlockTypeface(Typeface.MONOSPACE)
                        .codeBlockMargin(Math.round(12f * density))
                        .blockQuoteColor(hairline)
                        .blockQuoteWidth(Math.round(3f * density))
                        .listItemColor(secondary)
                        .linkColor(link)
                        .headingBreakHeight(0)
                        .headingTextSizeMultipliers(HEADING_SIZES)
                        .thematicBreakColor(hairline)
                        .thematicBreakHeight(Math.max(1, Math.round(density)));
            }

            @Override
            public void afterRender(@NonNull Node node, @NonNull MarkwonVisitor visitor) {
                if (!scaleTables) {
                    return;
                }
                SpannableBuilder builder = visitor.builder();
                List<SpannableBuilder.Span> spans = builder.getSpans(0, builder.length());
                for (SpannableBuilder.Span span : spans) {
                    if (span.what instanceof TableRowSpan) {
                        builder.setSpan(
                                new RelativeSizeSpan(TABLE_TEXT_SCALE),
                                span.start,
                                span.end,
                                span.flags
                        );
                    }
                }
            }
        };
    }

    /** Full Markdown renderer with native table formatting for completed messages and committed table rows. */
    public static Markwon create(Context context) {
        float density = context.getResources().getDisplayMetrics().density;
        int cellPadding = Math.round(8f * density);
        int borderWidth = Math.max(1, Math.round(density));
        TableTheme tableTheme = TableTheme.buildWithDefaults(context)
                .tableCellPadding(cellPadding)
                .tableBorderWidth(borderWidth)
                .tableBorderColor(ContextCompat.getColor(context, R.color.chat_composer_stroke))
                .tableHeaderRowBackgroundColor(ContextCompat.getColor(context, R.color.chat_table_header_bg))
                .tableOddRowBackgroundColor(ContextCompat.getColor(context, R.color.chat_table_odd_bg))
                .tableEvenRowBackgroundColor(Color.TRANSPARENT)
                .build();
        return Markwon.builder(context)
                .usePlugin(MarkdownMathPlugin.create())
                .usePlugin(TablePlugin.create(tableTheme))
                .usePlugin(syntaxPlugin(context))
                .usePlugin(chatThemePlugin(context, true))
                .build();
    }

    /**
     * Streaming Markdown renderer without TablePlugin so non-table content and
     * incomplete table headers render rich Markdown/math/code live without
     * mid-line table layout churn; committed table rows switch to [create].
     */
    public static Markwon createStreaming(Context context) {
        return Markwon.builder(context)
                .usePlugin(MarkdownMathPlugin.create())
                .usePlugin(syntaxPlugin(context))
                .usePlugin(chatThemePlugin(context, false))
                .build();
    }
}
