// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package com.nvidia.xrai.streamkitsample

import android.app.Application
import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.mockito.Mockito

class ConnectionConfigTests {
    @Test fun sampleUsesIndependentConnectionFields() {
        val application = Mockito.mock(Application::class.java)
        Mockito.`when`(application.applicationContext).thenReturn(application)
        Mockito.`when`(application.getSharedPreferences("streamkit.settings", 0))
            .thenReturn(Mockito.mock(SharedPreferences::class.java))
        val model = AppViewModel(application)
        val defaultTokenURL = "https://192.168.1.100:8080/token"
        assertEquals("wss://192.168.1.100:8080", model.connectionConfig().liveKitURL)
        assertEquals(defaultTokenURL, model.connectionConfig().tokenURL)

        model.hubURL = "https://hub.example:8080"
        model.liveKitURL = " wss://[2001:db8::1]:7883/signal "
        assertEquals("wss://[2001:db8::1]:7883/signal", model.connectionConfig().liveKitURL)
        assertEquals(defaultTokenURL, model.connectionConfig().tokenURL)

        model.tokenServerURL = " "
        assertNull(model.connectionConfig().tokenURL)

        model.tokenServerURL = " https://issuer.example/tenant/token?region=local "
        assertEquals("https://issuer.example/tenant/token?region=local", model.connectionConfig().tokenURL)
        model.tokenInput = " signed-token "
        assertEquals("signed-token", model.connectionConfig().token)
    }
}
