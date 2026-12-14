# Campioni dei dati (Gate G2)

## code-python

```text
"""Pytest plugin."""

import os
import sys

import pytest

from fault_localization.tracing import TRACER
from fault_localization.localization import update_executions, calc_scores
from fault_localization.display import generate_output


LOCALIZATION_DIR = None
N_LINES = 1


def pytest_addoption(parser):
    group = parser.getgroup('fault-localization', 'fault localization')
    group.addoption('--localize', help="directory in which to localize faults")
    group.addoption('--n-hotspots', type=int, default=1, help="number of top-ranking lines to display")


def pytest_configure(config):
    glo
```

```text
#!/usr/bin/python
# -*- coding: utf-8 -*-
#
# Copyright 2014 The Plaso Project Authors.
# Please see the AUTHORS file for details on individual authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See
```

## code-javascript

```text
const firstNumber = process.argv[2];
const secondNumber = process.argv[3];

const sum = Number(firstNumber) + Number(secondNumber);

console.log(`the sum of the two (${firstNumber}, ${secondNumber}) is ${sum}`);

const nowMs = Date.now();
const oneDayMS = 24 * 60 * 60 * 1000;
const yesterday = new Date(nowMs - oneDayMS);
const yesterdayFormated = yesterday.toLocaleDateString();

console.log(`Yesterday was ${yesterdayFormated}`);
```

```text
'use strict';

var qcluster = require('../');
var qm = qcluster.createCluster();

if (qcluster.isMaster) {
    var startedCount = 0;
    var child = qm.forkChild(function(err, child) {
        console.log("child started");
        setTimeout(process.exit, 100);
    })
    child.on('started', function() {
        startedCount += 1;
    })
    child.once('exit', function() {
        console.log("startedCount = %d", startedCount);
        qcluster._delayExit();
    });
}
else {
    qcluster.sendToParent('started');
    qcluster.sendToParent('started');
    qcluster.sendToParent('started');
    qc
```

## code-typescript

```text
import { IRenderMime, IRenderMimeRegistry } from '@jupyterlab/rendermime';
import { Widget } from '@lumino/widgets';
import moment from 'moment';
import { IComment } from '../../tokens';
import { generateNode } from '../../utils';

/**
 * CommentWidget properties
 */
export interface ICommentWidgetProps {
  /**
   * Comment to be displayed
   */
  comment: IComment;
  /**
   * Rendermime registry
   */
  renderMime: IRenderMimeRegistry;
}

/**
 * Comment widget
 */
export class CommentWidget extends Widget {
  constructor(props: ICommentWidgetProps) {
    const { comment, renderMime } = props;
```

```text
import { Controller, Get, Post, Body } from '@nestjs/common';
import { ServicesService } from './services.service';
import { ServiceDTO } from './models/service.dto';

@Controller('services')
export class ServicesController {
  constructor(private servicesService: ServicesService) {}

  @Get()
  async getServices() {
    try {
      const services = await this.servicesService.getServices();
      return services;
    } catch (error) {
      return error;
    }
  }

  @Post('/create')
  async createBarber(@Body() service: ServiceDTO) {
    try {
      const newService = await this.servicesServi
```

## code-java

```text
package com.netease.nim.camellia.redis.proxy.hbase;

import com.netease.nim.camellia.redis.CamelliaRedisTemplate;
import com.netease.nim.camellia.redis.proxy.hbase.conf.RedisHBaseConfiguration;
import com.netease.nim.camellia.redis.proxy.util.Utils;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static com.netease.nim.camellia.redis.proxy.hbase.util.RedisHBaseUtils.*;

/**
 *
 * Created by caojiajun on 2020/3/5.
 */
public class RedisHBaseCommonMixClient {

    private final CamelliaRedisTemplate redisTemplate;
    private final RedisHBaseZSetMixClient zSetMi
```

```text
package vip.ruoyun.permission.pro;


import android.content.Intent;
import android.net.Uri;
import android.provider.Settings;
import android.view.View;

import java.util.HashSet;
import java.util.Set;

import vip.ruoyun.helper.avoid.AvoidOnResultHelper;
import vip.ruoyun.permission.pro.ui.AgainRequestDialog;
import vip.ruoyun.permission.pro.ui.AlwaysDeniedDialog;
import vip.ruoyun.permission.pro.ui.RequestPromptDialog;


public class DefaultAction implements IAction {

    private RequestPromptDialog requestPromptDialog;
    private AlwaysDeniedDialog alwaysDeniedDialog;
    private AgainReque
```

## code-cpp

```text
#include <iostream>
#include <string>
#include <sstream>
#include "lstack.cpp"

#include "arithmetic.h"
#include "arithmetic_tests.h"


double Arithmetic::calculateRPN(std::string rpn) {
  std::istringstream rpns(rpn);
  RPNCalculator rpnc;
  char c;
  while(rpns >> c)
    rpnc << c;
  return rpnc.result();
}

std::string Arithmetic::toRPN(std::string expr) {
  std::istringstream exprs(expr);
  std::ostringstream rpns;
  RPNConverter<> rpnc(rpns);
  char c;
  while (exprs >> c)
    rpnc << c;

  rpnc.flush();
  
  return rpns.str();
}

double Arithmetic::calculateExpr(std::string expr) {
  // 
```

```text
/*
* original : http://book.algospot.com/tarjan.html
*/
#pragma once
#include <vector>
#include <stack>
#include <algorithm>

namespace SCC {
	using namespace std;

	// 그래프의 인접 리스트 표현
	vector<vector<int> > adj;

	// 각 정점의 컴포넌트 번호. 컴포넌트 번호는 0 부터 시작하며, 
	// 같은 강결합 컴포넌트에 속한 정점들의 컴포넌트 번호가 같다.
	vector<int> sccId;

	// 각 정점의 발견 순서와 scc() 종료 여부
	vector<int> discovered, finished;

	// 정점의 번호를 담는 스택
	stack<int> st;

	int sccCounter, vertexCounter;

	// here 를 루트로 하는 서브트리에서 역방향 간선으로 닿을 수 있는 최소의 발견 순서를
	// 반환한다.
	int scc(int here) {
		int ret = discovered[here] = vertexCounter++;
		// 스택에 here 를 넣는다. her
```

## code-c

```text
#include <stdio.h> // biblioteca padrão de entrada e saída e de definições de constantes, variáveis e tipos.
#include <stdlib.h> // biblioteca padrão de alocação de memória, controle de processos e conversões, entre outros. 
#include <ctype.h> // biblioteca para classificar caracteres ASCII
#include <string.h> // biblioteca com funções para manipular strings

int main()
{
  



  return 0;
};


```

```text
/* temp.c  -  Temporary file registry
 * 
 * Copyright 1992-1998 Werner Almesberger
 * Copyright 1999-2006 John Coffman
 * Copyright 2009-2011 Joachim Wiedorn
 * All rights reserved.
 * 
 * Licensed under the terms contained in the file 'COPYING'
 * in the source directory.
 */

#define _GNU_SOURCE
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>

#include "lilo.h"
#include "common.h"
#ifndef LILO_BINARY
#include "temp.h"
#include "loader.i"


typedef struct _temp {
    char *name;
    struct _temp *next;
} TEMP;


static TEMP *list = NULL;


void temp_register(cha
```

## code-csharp

```text
﻿using System;
using System.Linq;
using Binance.Client;
using Binance.WebSocket;
using Xunit;

namespace Binance.Tests.WebSocket
{
    public class DepthWebSocketClientTest
    {
        [Fact]
        public void Throws()
        {
            var client = new DepthWebSocketClient();

            Assert.Throws<ArgumentNullException>("symbol", () => client.Subscribe((string)null));
            Assert.Throws<ArgumentNullException>("symbol", () => client.Subscribe(string.Empty));
        }

        [Fact]
        public void Subscribe()
        {
            var client = new DepthWebSocketClient
```

```text
﻿using Estranged.Automation.Shared;
using System;
using System.Linq;
using System.Net.Http;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace Estranged.Automation.Lambda.QuarterHour
{
    public class Scraper
    {
        private readonly HttpClient httpClient;
        private readonly ISeenItemRepository seenItemRepository;

        public Scraper(HttpClient httpClient, ISeenItemRepository seenItemRepository)
        {
            this.httpClient = httpClient;
            this.seenItemRepository = seenItemRepository;
        }

        pub
```

## code-go

```text
package apihelper

import (
	"errors"
	"io/ioutil"
	"net/http"
	"net/http/httptest"
	"testing"
)

func validateCodeAndHeader(resp *http.Response, t *testing.T, statusCode int, contentType string) {

	if statusCode != resp.StatusCode {
		t.Errorf("statusCode mismatch: expected %v, actual %v", statusCode, resp.StatusCode)
	}
	if contentType != resp.Header.Get("Content-Type") {
		t.Errorf("ContentType mismatch: expected %v, actual %v",
			contentType, resp.Header.Get("Content-Type"))
	}
}

func TestWriteJSON(t *testing.T) {
	expectedStatusCode := 200
	expectedContentType := "application/json; cha
```

```text
package doc

import (
	"path"
	"sort"
	"strconv"
	"strings"

	"github.com/hashicorp/hcl/hcl/ast"
)

// Input represents a terraform input variable.
type Input struct {
	Name        string
	Description string
	Default     *Value
	Type        string
}

// Value returns the default value as a string.
func (i *Input) Value() string {
	if i.Default != nil {
		switch i.Default.Type {
		case "string":
			return i.Default.Literal
		case "map":
			return "<map>"
		case "list":
			return "<list>"
		}
	}

	return "required"
}

// Value represents a terraform value.
type Value struct {
	Type    string
	Li
```

## code-rust

```text
use super::Router;

#[derive(Debug)]
pub(super) enum Endpoint<T> {
    Data(T),
    Router(Router<T>),
}

impl<T> From<T> for Endpoint<T> {
    fn from(x: T) -> Self {
        Self::Data(x)
    }
}

impl<T> From<Router<T>> for Endpoint<T> {
    fn from(x: Router<T>) -> Self {
        Self::Router(x)
    }
}

impl<T> Endpoint<T> {
    #[inline]
    pub(super) fn is_router(&self) -> bool {
        match self {
            Self::Data(_) => false,
            Self::Router(_) => true,
        }
    }
}

```

```text
#![feature(asm, panic_info_message, alloc_error_handler)]

#![no_std]
#![no_main]

extern crate rlibc;
extern crate elf_rs;
extern crate alloc;
extern crate uefi;
extern crate option_parser;
extern crate boot_common;

use elf_rs::Elf;

use uefi::{ EFIHandle, SimpleTextOutputInterface };
use uefi::{ EFILoadedImageProtocol, LOADED_IMAGE_GUID };
use uefi::{ SystemTable };

use uefi::graphics::{ EFIGraphicsOutputProtocol, GRAPHICS_OUTPUT_PROTOCOL_GUID };
use uefi::fs::{ EFISimpleFilesystem, EFIFileHandle, SIMPLE_FILESYSTEM_GUID };
use uefi::memory::{ EFIMemoryMap, EFIMemoryType, EFIAllocateType };
```

## code-php

```text
<?php

namespace App\Admin;

use App\Models\Model;
class AdminRoleAdmin extends Model
{
    protected $table = "admin_role_admin";
    public $timestamps = false;

}

```

```text
<?php

namespace App\Http\Controllers;

use App\Http\Requests\ContactFormRequest;
use Illuminate\Http\Request;
use App\Http\Requests;
use App\Mail\ContactEmail;


class ContactController extends Controller
{

  public function form(){
    return view("contact");
  }

  public function store(Request $request){

    $contact = [];
    $contact['name'] = $request->get('name');
    $contact['email'] = $request->get('email');
    $contact['message'] = $request->get('message');

    \Mail::to($contact['email'])->send(new ContactEmail($contact));

    flash('Your message has been sent!')->success();

```

## code-shell

```text
#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'

appvars_create() {
    local APPNAME=${1-}
    APPNAME=${APPNAME^^}
    local FILENAME=${APPNAME,,}
    local APPTEMPLATES="${SCRIPTPATH}/compose/.apps/${FILENAME}"
    info "Creating environment variables for ${APPNAME}."
    while IFS= read -r line; do
        local VAR_LABEL=${line}
        local SET_VAR=${VAR_LABEL^^}
        if grep -q -P "^${SET_VAR}=" "${COMPOSE_ENV}"; then
            continue
        fi

        local DEFAULT_VAL
        DEFAULT_VAL=$(grep --color=never -Po "\scom\.dockstarter\.appvars\.${VAR_LABEL}: \K.*" "${APPTEMP
```

```text
#!/bin/sh
#
# Linux configuration for building OpenSSL for Android
#
# note: do not forget you will need to run the following in the 
#       android-sdk-macos directory if you are using a relatively new
#	version of the Android SDK where the tools are not included in
#	the base download
#		tools/android update sdk --no-ui
#
make "$@" 2>&1 | tee -a LOG

```

## code-ruby

```text
class CountryDataCliGem::API

    def self.get_data
        response = RestClient.get("https://restcountries.eu/rest/v2/all")
        country_array = JSON.parse(response)
        country_array.each do |country|
            CountryDataCliGem::Country.new(country)
        end
    end

end
```

```text
require 'spec_helper'

describe LatitudeValidator do
  context "Latitude has a valid value" do
    let(:klass) do
      Class.new do
        include ActiveModel::Validations
        attr_accessor :lat
        validates :lat, latitude: true
      end
    end

    subject { klass.new }

    it { should allow_value(-90).for(:lat) }
    it { should allow_value(90).for(:lat) }
    it { should allow_value(0).for(:lat) }
    it { should allow_value(9.33).for(:lat) }

    it { should_not allow_value(-90.1).for(:lat) }
    it { should_not allow_value(90.1).for(:lat) }

    it { should_not allow_value(n
```

## code-swift

```text
//
//  Commands+Generate.swift
//  Prism
//
//  Created by Shai Mishali on 31/03/2019.
//  Copyright © 2019 Gett. All rights reserved.
//

import Foundation
import ArgumentParser
import PrismCore
import Yams
import ZeplinAPI

// MARK: - Generate command
struct Generate: ParsableCommand {
    static var configuration = CommandConfiguration(
        commandName: "generate",
        abstract: "Generate text style and colors definitions from a set of templates and store the resulting output to the provided paths"
    )
    
    @Option(name: .shortAndLong, help: "Zeplin Project ID to generate text
```

```text
//
//  OrangeScreen.swift
//  ScreenObjectTestHelper_ExampleUITests
//
//  Created by Demian Tejo on 20/8/18.
//  Copyright © 2018. All rights reserved.
//
import ScreenObjectTestHelper

class OrangeScreen: BaseScreen {
    private lazy var label = element("orange_label")
    private lazy var backButton = getBackButton()
    override func waitForElements() {
        waitFor(element: label)
        waitFor(element: backButton)
    }
    
    func pressBack() -> InitScreen {
        backButton.tap()
        return InitScreen()
    }
}

```

## code-markdown

```text
# D-MO capture prototype

This project is part of a study project in the computer science departement
of INSA Rennes.

Its goal is to learn how to capture Leap Motion data, as well as recording
data about gestures made by different subjects. This data will later be used
to recognize gestures made by a user.

## Data

Data about gestures is stored in `gestures/[gesture_name]/[subject_name]/`.
These folders contain several XML files containing the different recordings.

For convenience, you can compress it with `make compressGestures`, and then
decompress it using `make decompressGestures`.

## 
```

```text
---
parent: Getting into the code
nav_order: 1
---
# JabRef's development strategy

We aim to keep up to high-quality code standards and use code quality tools wherever possible.

To ensure high code-quality,

* We follow the principles of [Java by Comparison](https://java.by-comparison.com).
* We follow the principles of [Effective Java](https://www.oreilly.com/library/view/effective-java-3rd/9780134686097/).
* We use [Design Patterns](https://java-design-patterns.com/patterns/) when applicable.
* We document our design decisions using the lightweight architectural decision records [MADR](htt
```

## opencodeinstruct

```text
You are given a JSON file containing nested objects and arrays. Your task is to write a Python script that reads this JSON file and extracts all URLs present in it. Assume URLs start with "http://" or "https://". The JSON structure can be arbitrary, but URLs are always strings.

**Sample Input (data.json):**
```json
{
    "name": "John",
    "age": 30,
    "links": ["http://example.com", {"url": "http://example.org"}]
}
```

**Sample Output:**
```
http://example.com
http://example.org
```

```python
import json
import re

def extract_urls(data):
    """
    Recursively extracts all URLs from a
```

```text
You are tasked with implementing a simple bank account system. Your system should support the following operations:
- **Deposit**: Add a specified amount to the account balance. The deposit amount must be positive.
- **Withdraw**: Subtract a specified amount from the account balance. The withdrawal amount must be positive and should not exceed the current balance.
- **Check Balance**: Return the current balance of the account.

Implement a class `BankAccount` with the following methods:
- `__init__(self, initial_balance=0)`: Initializes the bank account with an optional initial balance.
- `dep
```

## fineweb-edu

```text
The global water quality database GEMStat
The Global Water Quality database and information system GEMStat is hosted, operated, and maintained by the International Centre for Water Resources and Global Change (ICWRGC) in Koblenz, Germany, within the framework of the GEMS/Water Programme of the United Nations Environment Programme (UNEP), and in cooperation with the Federal Institute of Hydrology. GEMStat hosts water quality data of ground and surface waters providing a global overview of the condition of water bodies and the trends at global, regional and local levels.
At present, the growing 
```

```text
The Secret Pollutants of Indoor Air
Is the drive towards better insulated buildings and the continued use of harsher cleaning chemicals exposing us to a new cocktail of indoor air pollutants?
New research on human exposure to air pollutants indicate that indoor level of pollutants may be 2 to 5 times – and occasionally more than 100 times – higher than outdoor levels. Considering most people spend about 90% of their time indoors the health effects of these high levels of pollutants is of growing concern.
Several hundred various types of Volatile Organic Compounds (VOCs) can be detected in the 
```

## fineweb2-ita

```text
Primi passi in Debian
Bentornati! Settimana scorsa siamo riusciti finalmente ad installare una distro a nostro piacimento ( in particolare Debian).
Vediamo adesso di imparare ad utilizzare alcune sue funzioni per entrarci in confidenza!
Innanzitutto possiamo osservare che ha un ambiente desktop (GNOME) graficamente non troppo distante dal comunemente utilizzato windows.
Vediamo in alto a sinistra il pulsante per Applicazioni, dove possiamo trovare tutte quelle installate di default (abbiamo utilizzato solo il primo cd)
Browser
Come browser principale preinstallato in buona parte delle distro d
```

```text
I progetti che sviluppiamo dipendono sempre più da componenti esterni: pensiamo a gli script provenienti dal mondo open source oppure alle librerie che servizi come Amazon AWS o Facebook Developer mettono a disposizione gratuitamente per integrare i nostri progetti con i servizi che offrono. Aggiungere queste librerie ai progetti, tenerle sempre aggiornate e poterle gestire può essere uno spreco di tempo, meglio concentrarsi sul progetto stesso. Composer è un tool che ci aiuta proprio in questo: è un dependecy manager scritto in PHP che ci permette di installare e aggiornare le librerie estern
```
